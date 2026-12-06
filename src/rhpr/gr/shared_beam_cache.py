"""Keep one historical KV prefix per user during T5 SID beam search."""

import torch
from torch.nn import functional as F

from rhpr.gr.yambda_dual_attention import clamp_fp16


class SharedBeamCache:
    def __init__(self, history, observed, beam_width, max_steps):
        if hasattr(history, 'self_attention_cache'):
            history = history.self_attention_cache
        self.observed = observed.bool()
        self.batch_size, self.history_length = observed.shape
        self.beam_width = beam_width
        self.max_steps = max_steps
        self.steps = 0
        self.same_beam = torch.eye(beam_width, dtype=torch.bool, device=observed.device)

        def pack(prefix):
            shape = (*prefix.shape[:-2], self.history_length + beam_width * max_steps, prefix.shape[-1])
            packed = prefix.new_empty(shape)
            packed[..., :self.history_length, :].copy_(prefix)
            return packed

        self.layers = [(pack(layer.keys), pack(layer.values)) for layer in history.layers]

    def reorder_cache(self, parents):
        # The final selection only returns IDs and scores.
        if self.steps == self.max_steps:
            return
        parents = parents.reshape(self.batch_size, self.beam_width) % self.beam_width
        for key, value in self.layers:
            for packed in (key, value):
                tail = packed.narrow(-2, self.history_length, self.steps * self.beam_width)
                suffix = tail.unflatten(-2, (self.steps, self.beam_width))
                indices = parents[:, None, None, :, None].expand_as(suffix)
                suffix.copy_(suffix.gather(-2, indices))

    def readout(self, stack, inputs):
        self.steps += 1
        start = self.history_length + (self.steps - 1) * self.beam_width
        end = start + self.beam_width
        attention = stack.block[0].layer[0].SelfAttention

        # Each group of beam_width slots represents the same SID position.
        seen = self.history_length + self.steps - 1
        bias = attention.compute_bias(1, seen + 1, past_seen_tokens=seen)
        bias = torch.cat((bias[..., :self.history_length],
                          bias[..., self.history_length:].repeat_interleave(self.beam_width, dim=-1)), dim=-1)
        visible = torch.cat((self.observed[:, None, :].expand(-1, self.beam_width, -1),
                             self.same_beam.repeat(1, self.steps).expand(self.batch_size, -1, -1)), dim=-1)
        bias = bias.masked_fill(~visible[:, None], float('-inf')).contiguous()
        # Keep the row strides aligned for CUDA's memory-efficient SDPA.
        if end % 8:
            bias = F.pad(bias, (0, -end % 8))[..., :end]

        states = stack.dropout(inputs.reshape(self.batch_size, self.beam_width, inputs.shape[-1]))
        for block, (key, value) in zip(stack.block, self.layers, strict=True):
            layer = block.layer[0]
            attention = layer.SelfAttention
            normalized = layer.layer_norm(states)
            shape = (*states.shape[:2], attention.n_heads, attention.key_value_proj_dim)
            query, new_key, new_value = (linear(normalized).view(shape).transpose(1, 2)
                                         for linear in (attention.q, attention.k, attention.v))
            key[..., start:end, :].copy_(new_key)
            value[..., start:end, :].copy_(new_value)
            context = F.scaled_dot_product_attention(query, key[..., :end, :], value[..., :end, :],
                                                     attn_mask=bias, scale=attention.scaling)
            delta = attention.o(context.transpose(1, 2).reshape(*states.shape[:2], -1))
            states = clamp_fp16(states + layer.dropout(delta))
            states = clamp_fp16(block.layer[-1](states))
        return stack.dropout(stack.final_layer_norm(states)).reshape_as(inputs)
