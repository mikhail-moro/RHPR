"""Parallel head routing and serial local-then-global D4 attention."""
from copy import deepcopy

import torch
from torch import nn

TRIALS = ('parallel_heads_d4_101', 'serial_heads_d4_101')
HALF_HEADS = 3
LEVEL_HEAD_ROUTES = {
    'level_2211_d4_101': (0, 0, 1, 1, 2, 3),
    'dense2_level1111_d4_101': (-1, -1, 0, 1, 2, 3),
}


def validate_scratch_pilot(config, parent):
    from rhpr.gr.yambda_item_decoder import validate_pinned_pilot

    trials = LEVEL_HEAD_ROUTES if config.get('level_heads_pilot') else TRIALS
    if config.get('item_aggregate_pilot'):
        from rhpr.gr.yambda_aggregate_heads import AGGREGATE_TRIALS

        trials = (*LEVEL_HEAD_ROUTES, *AGGREGATE_TRIALS)
    expected = [dict(id=name, predictor='d4_dual_attention', seed=101, decoder_window=None,
                     physical_batch_size=16) for name in trials]
    return validate_pinned_pilot(config, parent, expected)


class SerialAttentionBlock(nn.Module):
    def __init__(self, first, second, feed_forward):
        super().__init__()
        self.layer = nn.ModuleList((first, second, feed_forward))

    def forward(self, hidden_states, attention_mask=None, position_bias=None,
                encoder_hidden_states=None, encoder_attention_mask=None,
                encoder_decoder_position_bias=None, past_key_values=None, **kwargs):
        if encoder_hidden_states is not None:
            raise ValueError('Serial attention is decoder-only')
        if position_bias is None:
            length = hidden_states.shape[1]
            past = past_key_values.get_seq_length() if past_key_values is not None else 0
            past = past.clone() if isinstance(past, torch.Tensor) else past
            position_bias = self.layer[0].SelfAttention.compute_bias(length, past + length,
                                                                     device=hidden_states.device,
                                                                     past_seen_tokens=past)
        for start, attention in zip((0, HALF_HEADS), (self.layer[0], self.layer[1]), strict=True):
            heads = slice(start, start + HALF_HEADS)
            routed = attention_mask
            if routed is not None and routed.shape[1] != 1:
                routed = routed[:, heads]
            hidden_states, _, _ = attention(hidden_states, attention_mask=routed,
                                             position_bias=position_bias[:, heads],
                                             past_key_values=past_key_values, **kwargs)
            hidden_states = clamp_fp16(hidden_states)
        return clamp_fp16(self.layer[-1](hidden_states)), position_bias, None


def clamp_fp16(states):
    if states.dtype != torch.float16:
        return states
    limit = torch.finfo(states.dtype).max
    limit = torch.where(states.isinf().any(), limit - 1000, limit)
    return states.clamp(min=-limit, max=limit)


def half_attention(config, original, stage, layer_idx):
    from transformers.models.t5.modeling_t5 import T5LayerSelfAttention

    source = original.SelfAttention
    has_bias = source.has_relative_attention_bias and stage == 0
    split = T5LayerSelfAttention(config, has_relative_attention_bias=has_bias, layer_idx=layer_idx)
    target = split.SelfAttention
    width = HALF_HEADS * source.key_value_proj_dim
    channels = slice(stage * width, (stage + 1) * width)
    with torch.no_grad():
        for old, new in ((source.q, target.q), (source.k, target.k), (source.v, target.v)):
            new.weight.copy_(old.weight[channels])
        target.o.weight.copy_(source.o.weight[:, channels])
        split.layer_norm.weight.copy_(original.layer_norm.weight)
    if has_bias:
        # T5Stack shares one six-channel relative position bias across blocks.
        # Each serial stage slices its own channels in forward().
        target.relative_attention_bias = source.relative_attention_bias
    return split


def serialise_attention(model):
    stack = model.decoder.decoder
    if len(stack.block) != 4 or stack.config.num_heads != 2 * HALF_HEADS:
        raise ValueError('Expected D4 with six equal-width heads')
    config = deepcopy(stack.config)
    config.num_heads = HALF_HEADS
    for index, block in enumerate(stack.block):
        first = half_attention(config, block.layer[0], 0, index * 2)
        second = half_attention(config, block.layer[0], 1, index * 2 + 1)
        stack.block[index] = SerialAttentionBlock(first, second, block.layer[-1])
    # The native T5 decoder allocates DynamicCache from config.num_layers.
    # Two half-width cache entries per block retain the original KV width.
    stack.config.num_layers = 2 * len(stack.block)
