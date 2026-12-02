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
DENSE_STAGE_CONTROL = 'sa_sa_d4_101'
STAGE_ROUTES = {
    'swa_lia_d4_101': (('swa', 'lia'), False),
    'lia_swa_d4_101': (('lia', 'swa'), False),
    'parallel_swa_lia_d4_101': (('swa', 'lia'), True),
    DENSE_STAGE_CONTROL: (('sa', 'sa'), False),
}
SWA_WINDOW_ITEMS = 4
WIDE_WINDOW_ITEMS = 8
W8_STAGE_TOTAL_HEADS = 12
W8_STAGE_ROUTES = {
    # Trials alternate between the two GPUs. Keep the predicted workloads balanced.
    'w8_d4_101': ('swa',),
    'lia_d4_101': ('lia',),
    'w8_lia_d4_101': ('swa', 'lia'),
    'sa_d4_101': ('sa',),
    'w8_w8_d4_101': ('swa', 'swa'),
    'lia_w8_d4_101': ('lia', 'swa'),
    'sa2_wide_d4_101': ('sa', 'sa'),
    'w8_lia_w8_d4_101': ('swa', 'lia', 'swa'),
    'sa3_wide_d4_101': ('sa', 'sa', 'sa'),
    'w8_w8_w8_d4_101': ('swa', 'swa', 'swa'),
}
W8_RESUME_TRIALS = ('sa3_wide_d4_101', 'w8_w8_w8_d4_101')
W8_PARALLEL_ROUTES = {
    'parallel_w8_lia_d4_101': ('swa', 'lia'),
    'parallel_w8_lia_w8_d4_101': ('swa', 'lia', 'swa'),
    'parallel_w8_w8_w8_d4_101': ('swa', 'swa', 'swa'),
    'parallel_w8_w8_d4_101': ('swa', 'swa'),
}
W8_GATED_ROUTES = {
    'gated_w8_lia_full_d4_101': False,
    'gated_w8_lia_aligned_d4_101': True,
}
W8_MERGE_ROUTES = {
    'gated_w8_lia_history_only_d4_101': 'sum',
    'gated_w8_lia_concat_d4_101': 'concat',
}
W8_CONCAT_FULL_TRIAL = 'gated_w8_lia_concat_full_d4_101'


def validate_scratch_pilot(config, parent):
    from rhpr.gr.yambda_item_decoder import validate_pinned_pilot

    trials = LEVEL_HEAD_ROUTES if config.get('level_heads_pilot') else TRIALS
    generator_overrides = None
    training_overrides = None
    execution_overrides = None
    if config.get('two_stage_attention_pilot'):
        trials = STAGE_ROUTES
    if config.get('w8_stage_pilot'):
        trials = W8_STAGE_ROUTES
        if 'w8_resume_source' in config:
            trials = W8_RESUME_TRIALS
        if config.get('w8_gated_pilot'):
            trials = W8_MERGE_ROUTES if config.get('w8_merge_pilot') else W8_GATED_ROUTES
            if config.get('w8_concat_full_pilot'):
                trials = (W8_CONCAT_FULL_TRIAL,)
                execution_overrides = {'kaggle_gpu': 'T4', 'worker_devices': ['cuda:0']}
        elif config.get('w8_parallel_pilot'):
            trials = W8_PARALLEL_ROUTES
        generator_overrides = {'num_heads': W8_STAGE_TOTAL_HEADS}
    if config.get('gpt2_window_pilot'):
        from rhpr.gr.yambda_gpt2_window import MATCHED_ROUTES, SID_TRIAL, TRIALS as GPT2_TRIALS

        trials = GPT2_TRIALS
        training_overrides = {'compile_training': None}
        if config.get('gpt2_matched_window_pilot'):
            trials = MATCHED_ROUTES
        elif config.get('gpt2_sid_window_pilot'):
            trials = (SID_TRIAL,)
            execution_overrides = {'kaggle_gpu': 'T4', 'worker_devices': ['cuda:0']}
    if config.get('local_qformer_pilot'):
        from rhpr.gr.yambda_qformer import TRIALS as QFORMER_TRIALS

        trials = QFORMER_TRIALS
    if config.get('item_aggregate_pilot'):
        from rhpr.gr.yambda_aggregate_heads import AGGREGATE_TRIALS

        trials = (*LEVEL_HEAD_ROUTES, *AGGREGATE_TRIALS)
    expected = [dict(id=name, predictor='d4_dual_attention', seed=101, decoder_window=None,
                     physical_batch_size=16) for name in trials]
    return validate_pinned_pilot(config, parent, expected, generator_overrides=generator_overrides,
                                 training_overrides=training_overrides, execution_overrides=execution_overrides)


class BranchGate(nn.Module):
    def __init__(self, width, *, sid_levels=None):
        super().__init__()
        self.logit = nn.Linear(width, 1)
        nn.init.zeros_(self.logit.weight)
        nn.init.zeros_(self.logit.bias)
        self.level_bias = None if sid_levels is None else nn.Parameter(torch.zeros(sid_levels))

    def forward(self, states, levels=None):
        logits = self.logit(states).float()
        if self.level_bias is not None:
            logits = logits + self.level_bias[levels, None]
        # Weight of the LIA branch, scaled so zero logits reproduce a plain sum.
        return torch.sigmoid(logits) * 2


class StagedAttentionBlock(nn.Module):
    def __init__(self, attentions, feed_forward, *, parallel=False, gate_history=False, gate_readout=False):
        super().__init__()
        self.layer = nn.ModuleList((*attentions, feed_forward))
        self.parallel = parallel
        self.heads_per_stage = attentions[0].SelfAttention.n_heads
        self.history_gate = self.readout_gate = None
        if gate_history or gate_readout:
            from rhpr.gr.ml1m_window_tiger import SID_LEVELS

            if not parallel or len(attentions) != 2:
                raise ValueError('Gating requires parallel W8 and LIA attention')
            width = attentions[0].SelfAttention.q.in_features
            if gate_history:
                self.history_gate = BranchGate(width)
            if gate_readout:
                self.readout_gate = BranchGate(width, sid_levels=SID_LEVELS)

    def forward(self, hidden_states, attention_mask=None, position_bias=None,
                encoder_hidden_states=None, encoder_attention_mask=None,
                encoder_decoder_position_bias=None, past_key_values=None, readout_levels=None,
                concat_plan=None, **kwargs):
        if encoder_hidden_states is not None:
            raise ValueError('Serial attention is decoder-only')
        if concat_plan is not None:
            from rhpr.gr.yambda_concat_attention import concat_delta

            delta = concat_delta((self.layer[0], self.layer[1]), hidden_states, attention_mask, position_bias,
                                 past_key_values, concat_plan)
            return clamp_fp16(self.layer[-1](clamp_fp16(hidden_states + delta))), position_bias, None
        if position_bias is None:
            length = hidden_states.shape[1]
            past = past_key_values.get_seq_length() if past_key_values is not None else 0
            past = past.clone() if isinstance(past, torch.Tensor) else past
            position_bias = self.layer[0].SelfAttention.compute_bias(length, past + length,
                                                                     device=hidden_states.device,
                                                                     past_seen_tokens=past)
        deltas = []
        for stage in range(len(self.layer) - 1):
            attention = self.layer[stage]
            start = stage * self.heads_per_stage
            heads = slice(start, start + self.heads_per_stage)
            routed = attention_mask
            if routed is not None and routed.shape[1] != 1:
                routed = routed[:, heads]
            bias = position_bias[:, heads]
            if self.parallel:
                # All branches read the same input. Add the residual only once.
                normalized = attention.layer_norm(hidden_states)
                if stage == 0:
                    gate_states = normalized
                output, _, _ = attention.SelfAttention(
                    normalized, mask=routed, position_bias=bias,
                    past_key_values=past_key_values, **kwargs)
                deltas.append(attention.dropout(output))
            else:
                hidden_states, _, _ = attention(hidden_states, attention_mask=routed,
                                                 position_bias=bias, past_key_values=past_key_values, **kwargs)
                hidden_states = clamp_fp16(hidden_states)
        if self.parallel:
            fusion = self.history_gate if readout_levels is None else self.readout_gate
            if fusion is not None:
                gate = fusion(gate_states, readout_levels).to(deltas[0].dtype)
                deltas = [(2 - gate) * deltas[0], gate * deltas[1]]
            hidden_states = clamp_fp16(hidden_states + sum(deltas[1:], deltas[0]))
        return clamp_fp16(self.layer[-1](hidden_states)), position_bias, None


def stage_attention_mask(observed, queries, *, stages, dense_boundary=True,
                         window_items=SWA_WINDOW_ITEMS, heads_per_stage=HALF_HEADS):
    from rhpr.gr.yambda_prefill_finetune import prefill_mask

    if queries == 1:
        return observed
    settings = {'swa': (window_items, False), 'lia': (0, True), 'sa': (queries, False)}

    def mask(stage):
        window, same_level = settings[stage]
        return prefill_mask(observed, queries, window_items=window, same_level=same_level,
                            dense_boundary=dense_boundary)

    if len(set(stages)) == 1:
        return mask(stages[0])
    masks = {stage: mask(stage).expand(-1, heads_per_stage, -1, -1) for stage in set(stages)}
    return torch.cat([masks[stage] for stage in stages], dim=1)


def clamp_fp16(states):
    if states.dtype != torch.float16:
        return states
    limit = torch.finfo(states.dtype).max
    limit = torch.where(states.isinf().any(), limit - 1000, limit)
    return states.clamp(min=-limit, max=limit)


def split_attention(config, original, stage, layer_idx):
    from transformers.models.t5.modeling_t5 import T5LayerSelfAttention

    source = original.SelfAttention
    has_bias = source.has_relative_attention_bias and stage == 0
    split = T5LayerSelfAttention(config, has_relative_attention_bias=has_bias, layer_idx=layer_idx)
    target = split.SelfAttention
    width = config.num_heads * source.key_value_proj_dim
    channels = slice(stage * width, (stage + 1) * width)
    with torch.no_grad():
        for old, new in ((source.q, target.q), (source.k, target.k), (source.v, target.v)):
            new.weight.copy_(old.weight[channels])
        target.o.weight.copy_(source.o.weight[:, channels])
        split.layer_norm.weight.copy_(original.layer_norm.weight)
    if has_bias:
        # T5Stack shares a full-width relative position bias across blocks.
        # Each serial stage slices its own channels in forward().
        target.relative_attention_bias = source.relative_attention_bias
    return split


def serialise_attention(model, *, stages=2, parallel=False, gated=False, gate_readout=True):
    stack = model.decoder.decoder
    if len(stack.block) != 4 or stages not in (2, 3) or stack.config.num_heads % stages:
        raise ValueError('Expected D4 with two or three equal-width attention stages')
    config = deepcopy(stack.config)
    config.num_heads //= stages
    for index, block in enumerate(stack.block):
        attentions = [split_attention(config, block.layer[0], stage, index * stages + stage)
                      for stage in range(stages)]
        # Last-block history K/V are projected before fusion. The merged history
        # output is discarded, so a gate there would have no training signal.
        stack.block[index] = StagedAttentionBlock(attentions, block.layer[-1], parallel=parallel,
                                                  gate_history=gated and index < len(stack.block) - 1,
                                                  gate_readout=gated and gate_readout)
    # The native T5 decoder allocates DynamicCache from config.num_layers.
    stack.config.num_layers = stages * len(stack.block)
