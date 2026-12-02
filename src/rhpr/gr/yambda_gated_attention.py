"""Level-aligned readout and gated fusion for the W8/LIA decoder."""
from functools import partial

import numpy as np
import torch

from rhpr.gr.ml1m_window_tiger import SID_LEVELS
from rhpr.gr.yambda_prefill_finetune import cached_readout_states


def lia_readout_mask(mask, key_positions, levels, boundary, starts, heads_per_stage):
    """Keep global tokens and the current target prefix in both branches."""
    relative_keys = key_positions - starts[:, None] - 2
    global_keys = (relative_keys == -2) | (relative_keys == -1)
    same_level = relative_keys[:, None, :] % SID_LEVELS == levels[:, None]
    target_prefix = key_positions >= boundary[:, None]
    visible = same_level | global_keys[:, None, :] | target_prefix
    lia = mask & visible[:, None]
    return torch.cat((mask.expand(-1, heads_per_stage, -1, -1),
                      lia.expand(-1, heads_per_stage, -1, -1)), dim=1)


def grouped_gated_readout(model, inputs, mask, cache, history_positions, query_positions, *,
                          level_aligned, heads_per_stage, concat=False):
    levels = torch.arange(len(query_positions), device=inputs.device) % SID_LEVELS
    plan = None
    if concat:
        from rhpr.gr.yambda_concat_attention import concat_layout

        plan = concat_layout(mask, len(history_positions), level_aligned=level_aligned)
    elif level_aligned:
        # The first target sees the complete observed prefix before its boundary.
        starts = mask[:, 0, 0, :len(history_positions)].int().argmax(dim=-1)
        keys = torch.cat((history_positions, query_positions))
        mask = lia_readout_mask(mask, keys, levels, query_positions - levels, starts, heads_per_stage)
    states = cached_readout_states(model, inputs, mask, cache, history_positions, query_positions,
                                   levels=levels, concat_plan=plan)
    return states.reshape(inputs.shape[0], -1, SID_LEVELS, inputs.shape[-1])


def generation_step(model, inputs, observed, cache, level, *, level_aligned, heads_per_stage, concat=False):
    keys = torch.arange(observed.shape[-1], device=inputs.device)
    levels = keys.new_full((1,), level)
    mask = observed[:, None, None, :].bool()
    plan = None
    if concat:
        from rhpr.gr.yambda_concat_attention import concat_layout

        plan = concat_layout(mask, len(keys) - 1, generation_level=level, level_aligned=level_aligned)
    elif level_aligned:
        starts = (~observed.bool()).sum(dim=-1)
        mask = lia_readout_mask(mask, keys, levels, keys[-1:] - levels, starts, heads_per_stage)
    states = cached_readout_states(model, inputs, mask, cache, keys[:-1], keys[-1:],
                                   levels=levels, concat_plan=plan)
    return states, cache


def history_prefill(model, tape, observed, *, history_mask, readout):
    length = tape.shape[1] - 1
    _, cache = model.decoder(sequence_embedding=tape[:, :-1],
                             attention_mask=history_mask(observed[:, :-1], length, dense_boundary=False),
                             encoder_output=None, encoder_attention_mask=None,
                             use_cache=True, past_key_values=None)
    return readout(model, tape[:, -1:], observed, cache, 0)


def probe_readout_gates(model, validation, sids):
    from rhpr.gr.experiment import _model_batch

    count = min(32, len(validation[0]))
    rows = np.random.default_rng(101).choice(len(validation[0]), count, replace=False)
    device = next(model.parameters()).device
    batch = _model_batch(*(part[rows] for part in validation), sids, device)
    per_block = [[] for _ in model.decoder.decoder.block]

    def collect(values, _gate, _inputs, weights):
        values.append(weights.float().mean() / 2)

    handles = [block.readout_gate.register_forward_hook(partial(collect, values))
               for block, values in zip(model.decoder.decoder.block, per_block, strict=True)]
    try:
        with torch.inference_mode():
            model.eval()
            model.generate(batch['attention_mask_encoder'], batch['input_ids'], batch['user_id'])
    finally:
        for handle in handles:
            handle.remove()
    if any(len(values) != SID_LEVELS for values in per_block):
        raise ValueError('Expected one gate observation per block and predicted level')
    return dict(validation_histories=count, mean_lia_weight_by_block_then_target_level=
                torch.stack([torch.stack(values) for values in per_block]).cpu().tolist())
