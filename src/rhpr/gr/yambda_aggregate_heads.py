"""Causal item summaries for the first two historical attention heads."""
import torch
from torch import nn
from torch.nn import functional as F

from rhpr.gr.yambda_dual_attention import clamp_fp16


AGGREGATE_TRIALS = {
    'avg_item_heads_d4_101': 'avg',
    'mlp_item_heads_d4_101': 'mlp',
    'avg_residual_item_heads_d4_101': 'avg_residual',
}


def enable_summary_mlp(model, *, residual):
    dim = model.decoder.decoder.config.d_model
    model.sid_summary_mlp = nn.Sequential(nn.Linear(4 * dim, dim), nn.GELU(), nn.Linear(dim, dim))
    model.sid_summary_residual = residual
    if residual:
        # Begin at Avg and let the ordered concatenation learn a correction.
        nn.init.zeros_(model.sid_summary_mlp[-1].weight)
        nn.init.zeros_(model.sid_summary_mlp[-1].bias)


def pool_items(model, item_states):
    if not hasattr(model, 'sid_summary_mlp'):
        return item_states.mean(dim=2)
    pooled = model.sid_summary_mlp(item_states.flatten(-2))
    if model.sid_summary_residual:
        pooled = item_states.mean(dim=2) + pooled
    return pooled


def prefill_plan(observed, attention):
    length = observed.shape[1]
    positions = torch.arange(length, device=observed.device)
    start = (~observed.bool()).sum(dim=1, keepdim=True)
    specials = start + positions[:2]
    routes = []
    for channel, columns in enumerate((positions[5::4], *(positions[2 + level::4] for level in range(4)))):
        is_summary = channel == 0
        heads = slice(0, 2) if is_summary else slice(channel + 1, channel + 2)
        valid_codes = (columns >= start + (5 if is_summary else 2)) & observed[:, columns].bool()
        key_positions = torch.cat((specials, columns.expand(observed.shape[0], -1)), dim=1)
        valid = torch.cat((specials < length, valid_codes), dim=1)
        relative = key_positions[:, None, :] - positions[:, None]
        buckets = attention._relative_position_bucket(relative, bidirectional=False,
                                                  num_buckets=attention.relative_attention_num_buckets,
                                                  max_distance=attention.relative_attention_max_distance)
        bias = F.embedding(buckets, attention.relative_attention_bias.weight[:, heads]).movedim(-1, 1)
        allowed = (valid[:, None, :] & (relative <= 0))[:, None]
        routes.append((heads, columns, bias.masked_fill(~allowed, float('-inf'))))
    return specials.clamp_max(length - 1), routes


def aggregate_cache(model, tape, observed):
    from transformers.cache_utils import DynamicCache

    stack = model.decoder.decoder
    cache = DynamicCache(config=stack.config)
    batch, length, dim = tape.shape
    first = stack.block[0].layer[0].SelfAttention
    specials, routes = prefill_plan(observed, first)
    states = stack.dropout(tape)
    complete_codes = 4 * routes[0][1].numel()
    for layer_index, block in enumerate(stack.block):
        layer = block.layer[0]
        attention = layer.SelfAttention
        normalized = layer.layer_norm(states)
        head_width = attention.key_value_proj_dim
        shape = (batch, length, attention.n_heads, head_width)
        query, key, value = (linear(normalized).view(shape).transpose(1, 2)
                             for linear in (attention.q, attention.k, attention.v))
        # Keep token-wise K/V available to the full readout at every layer.
        cache.update(key, value, layer_index)
        item_states = normalized[:, 2:2 + complete_codes].reshape(batch, complete_codes // 4, 4, dim)
        summaries = pool_items(model, item_states)
        summary_shape = (batch, complete_codes // 4, 2, head_width)
        summary_key, summary_value = (F.linear(summaries, linear.weight[:2 * head_width]).reshape(summary_shape).transpose(1, 2)
                                      for linear in (attention.k, attention.v))
        outputs = []
        for channel, (heads, columns, bias) in enumerate(routes):
            special_index = specials[:, None, :, None].expand(-1, heads.stop - heads.start, -1, head_width)
            user_key = key[:, heads].gather(2, special_index)
            user_value = value[:, heads].gather(2, special_index)
            context_key, context_value = ((summary_key, summary_value) if channel == 0 else
                                          (key[:, heads].index_select(2, columns), value[:, heads].index_select(2, columns)))
            outputs.append(F.scaled_dot_product_attention(
                query[:, heads], torch.cat((user_key, context_key), dim=2),
                torch.cat((user_value, context_value), dim=2), attn_mask=bias, scale=attention.scaling,
                dropout_p=attention.dropout if model.training else 0.0))
        combined = torch.cat(outputs, dim=1).transpose(1, 2).reshape(batch, length, -1)
        states = clamp_fp16(states + layer.dropout(attention.o(combined)))
        states = clamp_fp16(block.layer[-1](states))
    return cache


def aggregate_prefill(model, tape, observed):
    cache = aggregate_cache(model, tape[:, :-1], observed[:, :-1])
    return model.decoder(sequence_embedding=tape[:, -1:], attention_mask=observed, encoder_output=None,
                         encoder_attention_mask=None, use_cache=True, past_key_values=cache)
