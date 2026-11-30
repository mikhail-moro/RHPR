"""Causal D4 history mixing with short windows or predecessor convolutions."""
import json
from functools import partial

import torch
from torch import nn
from torch.nn import functional as F

from rhpr.gr.data import file_sha256
from rhpr.gr.ml1m_window_tiger import SID_LEVELS
from rhpr.gr.yambda_dual_attention import clamp_fp16

CONV_MODES = {
    'window4_d4_101': None,
    'conv_keys_d4_101': 'keys',
    'residual_conv_d4_101': 'residual',
}
W8_TRIAL = 'trials/window8_d4_101'
START_EPOCH = 10
PREDECESSORS = 3


def validate_pilot(config, parent):
    reference = json.loads((parent / 'run-manifest.json').read_text())['config']
    matched = ('generator', 'data', 'evaluation', 'expected_raw_case_sha256',
               'targets_per_user', 'quantizer', 'quantizer_seed', 'training', 'frozen_parent',
               'seed', 'generator_seeds')
    residual = config['transition_conv_pilot'] == 'residual'
    names = [name for name, mode in CONV_MODES.items() if (mode == 'residual') == residual]
    execution = reference['execution']
    if residual:
        execution = {**execution, 'kaggle_gpu': 'T4', 'worker_devices': ['cuda:0']}
    expected_trials = [dict(id=name, predictor='d4_prefill_finetune', seed=101, decoder_window=None,
                            physical_batch_size=16) for name in names]
    if (any(config[key] != reference[key] for key in matched) or config['trials'] != expected_trials
            or config['execution'] != execution):
        raise ValueError('Expected the registered D4 continuation from W8')
    weights = parent / W8_TRIAL / 'generator-best.pt'
    result = json.loads((parent / W8_TRIAL / 'trial-result.json').read_text())
    if result['seed'] != 101 or result['selection']['best_epoch'] != START_EPOCH or (
            result['window_items'], result['same_level_links']) != (8, False) or (
            result['best_checkpoint_sha256'] != file_sha256(weights)):
        raise ValueError('Expected the validation-selected W8 checkpoint')
    return weights


def enable_predecessor_conv(model):
    width = model.decoder.decoder.config.d_model
    model.predecessor_conv = nn.Conv1d(SID_LEVELS * width, width, PREDECESSORS, bias=False)
    nn.init.zeros_(model.predecessor_conv.weight)


def packed_window(observed, attention, window_items):
    """Pack one query group per SID. Special keys retain their original positions."""
    batch, length = observed.shape
    device = observed.device
    right_padding = (2 - length) % SID_LEVELS
    queries = torch.arange(-2, length + right_padding, device=device).reshape(-1, SID_LEVELS)
    start = (~observed.bool()).sum(dim=1)
    specials = start[:, None] + torch.arange(2, device=device)
    key_width = (2 + window_items * SID_LEVELS + 7) // 8 * 8
    candidates = queries[:, :1] - (window_items - 1) * SID_LEVELS
    candidates = candidates + torch.arange(key_width - 2, device=device)
    candidates = candidates.expand(batch, -1, -1)
    special_columns = specials[:, None].expand(-1, len(queries), -1)
    keys = torch.cat((special_columns, candidates), dim=-1)
    key_indices = keys.clamp(0, length - 1)
    rows = torch.arange(batch, device=device)[:, None, None]
    visible = (keys >= 0) & (keys < length) & observed.bool()[rows, key_indices]
    duplicate = (candidates == special_columns[:, :, :1]) | (candidates == special_columns[:, :, 1:])
    visible = visible & F.pad(~duplicate, (2, 0), value=True)
    relative = keys[:, :, None, :] - queries[None, :, :, None]
    allowed = visible[:, :, None, :] & (relative <= 0)
    # Padded queries are discarded. Giving them a key avoids fully masked SDPA rows.
    query_valid = ((queries >= 0) & (queries < length))[None] & observed.bool()[
        rows, queries.clamp(0, length - 1)]
    first_key = torch.arange(key_width, device=device) == 0
    allowed = torch.where(query_valid[..., None], allowed, first_key)
    buckets = attention._relative_position_bucket(
        relative, bidirectional=False, num_buckets=attention.relative_attention_num_buckets,
        max_distance=attention.relative_attention_max_distance)
    bias = attention.relative_attention_bias(buckets).permute(0, 1, 4, 2, 3)
    bias = bias.masked_fill(~allowed[:, :, None], float('-inf')).flatten(0, 1)
    tokens = (torch.arange(length, device=device)[None] >= start[:, None] + 2) & observed.bool()
    return key_indices, bias, tokens, right_padding


def predecessor_delta(conv, normalized, tokens, right_padding):
    """Input channels preserve the order of all four codes of each earlier item."""
    batch, length, width = normalized.shape
    states = normalized[:, 2:] * tokens[:, 2:, None]
    packed = F.pad(states, (0, 0, 0, right_padding)).reshape(batch, -1, SID_LEVELS * width)
    # Remove the output that would use the current item. The first item sees zeros.
    mixed = conv(F.pad(packed.transpose(1, 2), (PREDECESSORS, 0)))[..., :-1].transpose(1, 2)
    mixed = mixed.repeat_interleave(SID_LEVELS, dim=1)[:, :length - 2]
    return F.pad(mixed, (0, 0, 2, 0)) * tokens[..., None]


def attend_packed_window(q, k, v, keys, bias, right_padding, *, scale, dropout_p=0.0):
    batch, length, heads, head_dim = q.shape
    groups = keys.shape[1]
    rows = torch.arange(batch, device=q.device)[:, None, None]
    packed_q = F.pad(q, (0, 0, 0, 0, 2, right_padding))
    packed_q = packed_q.reshape(batch * groups, SID_LEVELS, heads, head_dim).transpose(1, 2)
    packed_k = k[rows, keys].flatten(0, 1).transpose(1, 2)
    packed_v = v[rows, keys].flatten(0, 1).transpose(1, 2)
    result = F.scaled_dot_product_attention(
        packed_q, packed_k, packed_v, attn_mask=bias.to(q.dtype), scale=scale,
        dropout_p=dropout_p)
    result = result.transpose(1, 2).reshape(batch, groups * SID_LEVELS, heads, head_dim)
    return result[:, 2:2 + length]


def history_cache(model, tape, observed, *, window_items, conv_mode):
    from transformers.cache_utils import DynamicCache

    stack = model.decoder.decoder
    cache = DynamicCache(config=stack.config)
    first = stack.block[0].layer[0].SelfAttention
    keys, bias, tokens, right_padding = packed_window(observed, first, window_items)
    states = stack.dropout(tape)
    batch, length, _ = states.shape
    for layer_idx, block in enumerate(stack.block):
        layer = block.layer[0]
        attention = layer.SelfAttention
        normalized = layer.layer_norm(states)
        if conv_mode == 'residual':
            delta = predecessor_delta(model.predecessor_conv, normalized, tokens, right_padding)
            states = clamp_fp16(states + delta)
            normalized = layer.layer_norm(states)
        shape = (batch, length, attention.n_heads, attention.key_value_proj_dim)
        k, v = (linear(normalized).reshape(shape) for linear in (attention.k, attention.v))
        cached_key = k
        if conv_mode == 'keys':
            delta = predecessor_delta(model.predecessor_conv, normalized, tokens, right_padding)
            cached_key = k + attention.k(delta).reshape(shape)
        # Key-only mixing leaves the residual stream and local attention unmodified.
        cache.update(cached_key.transpose(1, 2), v.transpose(1, 2), layer_idx)
        # The last layer's historical outputs are never read by a subsequent block.
        if layer_idx == len(stack.block) - 1:
            break
        result = attend_packed_window(
            attention.q(normalized).reshape(shape), k, v, keys, bias, right_padding,
            scale=attention.scaling,
            dropout_p=attention.dropout if model.training else 0.0)
        result = result.flatten(-2)
        states = clamp_fp16(states + layer.dropout(attention.o(result)))
        states = clamp_fp16(block.layer[-1](states))
    return cache


def history_prefill(model, tape, observed, *, window_items, conv_mode):
    cache = history_cache(model, tape[:, :-1], observed[:, :-1],
                          window_items=window_items, conv_mode=conv_mode)
    return model.decoder(sequence_embedding=tape[:, -1:], attention_mask=observed, encoder_output=None,
                         encoder_attention_mask=None, use_cache=True, past_key_values=cache)


def routes(model, trial_id):
    conv_mode = CONV_MODES[trial_id]
    window_items = 4 if conv_mode is None else 1
    architecture = 'packed_window4' if conv_mode is None else f'predecessor_conv_{conv_mode}'
    if conv_mode is not None:
        enable_predecessor_conv(model)
    options = dict(window_items=window_items, conv_mode=conv_mode)
    return architecture, window_items, partial(history_cache, **options), partial(history_prefill, **options)
