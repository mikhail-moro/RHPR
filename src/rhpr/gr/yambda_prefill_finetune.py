"""D4 fine-tuning with sparse historical states and dense per-target readout."""
from functools import partial
import json
from pathlib import Path
import random
from statistics import median

import numpy as np
import torch
from torch.nn import functional as F

from rhpr.gr.data import file_sha256
from rhpr.gr.experiment import _evaluate, _train_generator, _write
from rhpr.gr.ml1m_full_decoder import build_full_decoder, embed_prefix, generate_next
from rhpr.gr.ml1m_window_tiger import SID_LEVELS, load_cases
from rhpr.gr.sid import SidIndex
from rhpr.gr.sid_study import state_digest
from rhpr.gr.yambda_masked_decoder import CHECKPOINT_EPOCH

PREFILL_ROUTES = {
    'window8_d4_101': (8, False),
    'window8_same_level_d4_101': (8, True),
    'same_level_d4_101': (1, True),
}
TRIALS = tuple(PREFILL_ROUTES)


def prefill_mask(observed, queries, *, window_items, same_level, dense_boundary=True, split_heads=False,
                 head_levels=None):
    if queries == 1:
        return observed
    length = observed.shape[-1]
    if queries != length:
        raise ValueError('Expected whole prefill or a single cached readout query')
    positions = torch.arange(length, device=observed.device)
    if head_levels is not None:
        heads = torch.tensor(head_levels, device=observed.device)[:, None]
        levels = (positions - 2) % SID_LEVELS
        visible = ((heads == levels) | (heads < 0))[:, None, :]
    else:
        items = (positions - 2) // SID_LEVELS
        lag = items[:, None] - items
        visible = lag < window_items
        if same_level:
            levels = (positions - 2) % SID_LEVELS
            aligned = levels[:, None] == levels
            if split_heads:
                from rhpr.gr.yambda_dual_attention import HALF_HEADS

                visible = torch.cat((visible.expand(HALF_HEADS, -1, -1), aligned.expand(HALF_HEADS, -1, -1)))
            else:
                visible = visible | aligned
        if not split_heads:
            visible = visible.unsqueeze(0)
    if dense_boundary:
        # The last history token is the query for the first level of the next item.
        visible = visible | (positions[:, None] == length - 1)
    observed = observed.bool()
    start = (~observed).sum(dim=1, keepdim=True)
    special = (positions == start) | (positions == start + 1)
    return ((visible | special[:, None, None, :]) & (positions[:, None] >= positions)
            & observed[:, None, None, :])


def target_tape(model, batch):
    labels = batch['future_ids'].flatten(1)
    codes = torch.cat((batch['input_ids'], labels[:, :-1]), dim=1)
    observed = F.pad(batch['attention_mask_encoder'], (0, labels.shape[1] - 1), value=1)
    return embed_prefix(model, codes, observed, batch['user_id'])


def target_states(model, batch, *, window_items, same_level, split_heads=False, head_levels=None,
                  history_cache=None, history_mask=None, readout=None):
    """Share sparse history; each target has its own four dense causal queries."""
    tape, observed = target_tape(model, batch)
    _, length, _ = tape.shape
    sid_levels = model.num_hierarchies
    target_queries = batch['future_ids'].shape[1] * sid_levels
    # Build historical K/V once, with no dense boundary in the shared branch.
    # Every target would see a different boundary in autoregressive inference.
    if history_cache is None:
        if history_mask is None:
            history_mask = partial(prefill_mask, window_items=window_items, same_level=same_level,
                                   split_heads=split_heads, head_levels=head_levels)
        _, cache = model.decoder(sequence_embedding=tape,
                                 attention_mask=history_mask(observed, length, dense_boundary=False),
                                 encoder_output=None, encoder_attention_mask=None,
                                 use_cache=True, past_key_values=None)
    else:
        cache = history_cache(model, tape, observed)

    positions = torch.arange(length, device=tape.device)
    query_positions = positions[-target_queries:]
    within = torch.arange(target_queries, device=tape.device)
    groups = within // sid_levels
    boundary = query_positions - within % sid_levels
    cached = (positions < boundary[:, None]) & observed.bool()[:, None, :]
    # Dense queries see their own generated prefix and a READ-ONLY historical
    # prefix. A previous target's dense states never become this target's history.
    in_group = (groups[:, None] == groups) & (within[:, None] >= within)
    mask = torch.cat((cached, in_group.expand(observed.shape[0], -1, -1)), dim=-1)[:, None]

    decode = grouped_readout if readout is None else readout
    return decode(model, tape[:, -target_queries:], mask, cache, positions, query_positions)


def cached_readout_states(model, inputs, mask, cache, history_positions, query_positions, *, levels=None,
                         concat_plan=None):
    stack = model.decoder.decoder
    attention = stack.block[0].layer[0].SelfAttention
    key_positions = torch.cat((history_positions, query_positions))
    relative = key_positions - query_positions[:, None]
    buckets = attention._relative_position_bucket(relative, bidirectional=False,
                                                  num_buckets=attention.relative_attention_num_buckets,
                                                  max_distance=attention.relative_attention_max_distance)
    bias = attention.relative_attention_bias(buckets).permute(2, 0, 1)[None]
    current = stack.dropout(inputs)
    options = {} if levels is None else {'readout_levels': levels}
    if concat_plan is not None:
        options['concat_plan'] = concat_plan
    for block in stack.block:
        current, _, _ = block(current, attention_mask=mask, position_bias=bias, past_key_values=cache, **options)
    return stack.dropout(stack.final_layer_norm(current))


def grouped_readout(model, inputs, mask, cache, history_positions, query_positions):
    current = cached_readout_states(model, inputs, mask, cache, history_positions, query_positions)
    return current.reshape(inputs.shape[0], -1, model.num_hierarchies, inputs.shape[-1])


def sid_loss(model, states, targets):
    return sum(F.cross_entropy(head(states[:, :, level]).flatten(0, 1), targets[:, :, level].flatten())
               for level, head in enumerate(model.decoder.decoder_mlp))


def training_loss(model, batch, *, window_items, same_level, split_heads=False, head_levels=None,
                  history_cache=None, history_mask=None, readout=None):
    states = target_states(model, batch, window_items=window_items, same_level=same_level, split_heads=split_heads,
                           head_levels=head_levels, history_cache=history_cache, history_mask=history_mask,
                           readout=readout)
    return sid_loss(model, states, batch['future_ids'])


def evaluate(model, cases, index, config, output, label):
    metrics, predictions, scores = _evaluate(model, cases, index, config['training']['evaluation_batch_size'],
                                              'cuda:0', precision='fp32')
    contexts, users, targets = cases
    np.savez_compressed(output / f'{label}.npz', scores=scores, semantic_ids=predictions,
                        user_ids=users, target_item_ids=targets)
    prefix_hits = (predictions[:, :10] == index.sids[targets, None, :]).cumprod(axis=-1).any(axis=1)
    hits = (predictions[:, :10] == index.sids[targets, None, :]).all(axis=-1)
    ndcg = np.where(hits.any(axis=1), 1 / np.log2(hits.argmax(axis=1) + 2), 0)
    repeats = contexts == targets[:, None]
    recent = repeats[:, -8:].any(axis=1)
    groups = {'recent_repeat': recent, 'older_repeat_only': repeats.any(axis=1) & ~recent,
              'no_repeat': ~repeats.any(axis=1)}
    if any(config.get(name) for name in ('transition_conv_pilot', 'two_stage_attention_pilot',
                                         'local_qformer_pilot', 'w8_stage_pilot', 'gpt2_window_pilot')):
        familiar = ((contexts[:, :-1] == contexts[:, -1:]) & repeats[:, 1:]).any(axis=1)
        older = groups['older_repeat_only']
        groups.update(older_familiar_transition=older & familiar, older_no_familiar_transition=older & ~familiar)
    np.testing.assert_allclose(ndcg.mean(), metrics['ndcg@10'], atol=1e-10, rtol=0)
    return dict(metrics=metrics, prefix_hits_in_final_top10=prefix_hits.sum(axis=0).tolist(),
                cohorts={name: dict(users=int(mask.sum()), ndcg10=float(ndcg[mask].mean()),
                                    prefix_hits_in_final_top10=prefix_hits[mask].sum(axis=0).tolist())
                         for name, mask in groups.items() if mask.any()})


def run_trial(trial, plan):
    config = plan['config']
    root = Path(plan['parent'])
    output = Path(plan['output']) / 'trials' / trial['id']
    output.mkdir(parents=True)
    seed = trial['seed']
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    cases = load_cases(root, config)
    sids = np.load(root / 'frozen-indexes/items-42.npy', allow_pickle=False)
    index = SidIndex.from_full_sids(sids, width=256)
    generator = config['generator']
    wide_stage_pilot = config.get('w8_stage_pilot', False)
    gpt2_pilot = config.get('gpt2_window_pilot', False)
    gpt2_matched = config.get('gpt2_matched_window_pilot', False)
    build = build_full_decoder
    if gpt2_pilot:
        from rhpr.gr import yambda_gpt2_window as gpt2

        build = partial(gpt2.build_gpt2, matched_attention=gpt2_matched)
    model = build(sids, generator, seed, plan['source'])
    initial_details = {}
    transition_pilot = config.get('transition_conv_pilot', False)
    stage_pilot = config.get('two_stage_attention_pilot', False)
    qformer_pilot = config.get('local_qformer_pilot', False)
    checkpoint_epoch = CHECKPOINT_EPOCH
    if transition_pilot:
        from rhpr.gr.yambda_transition_conv import START_EPOCH, routes

        checkpoint_epoch = START_EPOCH
    if 'finetune_checkpoint' in plan:
        weights = Path(plan['finetune_checkpoint'])
        checkpoint = torch.load(weights, weights_only=True, map_location='cpu')
        if checkpoint['epoch'] != checkpoint_epoch:
            raise ValueError('Wrong D4 initialization epoch')
        model.load_state_dict(checkpoint['model'], strict=True)
        del checkpoint
        initial_details.update(source_epoch=checkpoint_epoch, initial_checkpoint_sha256=file_sha256(weights))
    else:
        dense_initializer = state_digest(dict(model.named_parameters()))
        if dense_initializer != plan['expected_seed_initialization']:
            raise ValueError('Fresh D4 initialization differs from the pinned weights')
        initial_details['dense_initializer_sha256'] = dense_initializer
    architecture = 'single_attention'
    head_levels = None
    history_cache = history_prefill = item_history_cache = None
    stage_mask = readout = None
    generation_readout = None
    split_heads = config.get('dual_attention_pilot', False) and not (config.get('level_heads_pilot') or stage_pilot)
    if gpt2_pilot:
        architecture = 'gpt2'
        window_items, same_level = None, False
        sid_window = not gpt2_matched and trial['id'] == gpt2.SID_TRIAL
        sdpa_mode = gpt2.MATCHED_ROUTES[trial['id']] if gpt2_matched else None
        if gpt2_matched:
            window_tokens = None if sdpa_mode == 'dense' else gpt2.WINDOW_TOKENS
        else:
            window_tokens = gpt2.WINDOW_TOKENS if sid_window else gpt2.TRIALS[trial['id']]
        history_options = dict(window_size=window_tokens, sid_window=sid_window, sdpa_mode=sdpa_mode)
        history_cache = partial(gpt2.history_cache, **history_options)
        history_prefill = partial(gpt2.history_prefill, **history_options)
        readout = gpt2.grouped_readout
        split_heads = False
        attention = model.decoder.decoder.h[0].attn
        initial_details.update(window_tokens=window_tokens, attention_heads=attention.num_heads,
                               attention_head_dim=attention.head_dim,
                               position_encoding='learned_absolute')
        if gpt2_matched:
            initial_details.update(history_mask=sdpa_mode, global_user_bos=sdpa_mode == 'sid_global')
        if sid_window or sdpa_mode in ('sid', 'sid_global'):
            window_items = 8
            initial_details.update(sid_aligned_window=True)
        if sid_window:
            initial_details.update(global_user_bos=True)
    elif qformer_pilot:
        from rhpr.gr.yambda_qformer import TRIALS as LOCAL_TRIALS, configure, item_training_loss

        kind = LOCAL_TRIALS[trial['id']]
        architecture = f'local_{kind}_queries_lia' if kind else 'item_boundary_window4'
        window_items, same_level = (2, True) if kind else (4, False)
        details, item_history_cache = configure(model, trial['id'], seed)
        initial_details.update(details)
        split_heads = False
    elif transition_pilot:
        initial_details['base_initial_state_sha256'] = state_digest(dict(model.named_parameters()))
        architecture, window_items, history_cache, history_prefill = routes(model, trial['id'])
        same_level = False
        torch.manual_seed(seed)
    elif stage_pilot or wide_stage_pilot:
        from rhpr.gr.yambda_dual_attention import (STAGE_ROUTES, SWA_WINDOW_ITEMS, W8_GATED_ROUTES, W8_MERGE_ROUTES,
                                                  W8_PARALLEL_ROUTES, W8_STAGE_ROUTES, WIDE_WINDOW_ITEMS,
                                                  serialise_attention, stage_attention_mask)

        gated = config.get('w8_gated_pilot', False)
        additional_merge = config.get('w8_merge_pilot', False)
        if wide_stage_pilot:
            parallel = config.get('w8_parallel_pilot', False)
            if gated:
                stages = ('swa', 'lia')
            else:
                stages = (W8_PARALLEL_ROUTES if parallel else W8_STAGE_ROUTES)[trial['id']]
            window = WIDE_WINDOW_ITEMS
        else:
            stages, parallel = STAGE_ROUTES[trial['id']]
            window = SWA_WINDOW_ITEMS
        heads_per_stage = generator['num_heads'] // len(stages)
        if len(stages) > 1:
            architecture = 'parallel' if parallel else 'serial'
            serialise_attention(model, stages=len(stages), parallel=parallel, gated=gated,
                                gate_readout=not additional_merge)
        torch.manual_seed(seed)
        window_items, same_level = window if 'swa' in stages else None, 'lia' in stages
        stage_mask = partial(stage_attention_mask, stages=stages, window_items=window,
                             heads_per_stage=heads_per_stage)
        initial_details.update(attention_stages=stages, heads_per_stage=heads_per_stage)
        if gated:
            from rhpr.gr.yambda_gated_attention import generation_step, grouped_gated_readout, history_prefill

            without_gates = {name: value for name, value in model.named_parameters()
                             if '.history_gate.' not in name and '.readout_gate.' not in name}
            if state_digest(without_gates) != config['expected_sum_initial_state_sha256']:
                raise ValueError('Gated W8/LIA base initialization differs from the fixed-sum control')
            if config.get('w8_concat_full_pilot'):
                merge, aligned = 'concat', False
            elif additional_merge:
                merge = W8_MERGE_ROUTES[trial['id']]
                aligned = merge == 'concat'
            else:
                merge, aligned = 'gated', W8_GATED_ROUTES[trial['id']]
            options = dict(level_aligned=aligned, heads_per_stage=heads_per_stage, concat=merge == 'concat')
            readout = partial(grouped_gated_readout, **options)
            generation_readout = partial(generation_step, **options)
            history_prefill = partial(history_prefill, history_mask=stage_mask, readout=generation_readout)
            initial_details.update(residual_merge='gated', readout_merge=merge, lia_readout_level_aligned=aligned)
    elif config.get('level_heads_pilot'):
        from rhpr.gr.yambda_dual_attention import LEVEL_HEAD_ROUTES

        window_items, same_level = None, False
        if trial['id'] in LEVEL_HEAD_ROUTES:
            architecture = 'fixed_level_heads'
            head_levels = LEVEL_HEAD_ROUTES[trial['id']]
            initial_details['head_key_levels'] = head_levels
        else:
            from rhpr.gr.yambda_aggregate_heads import AGGREGATE_TRIALS, aggregate_cache, aggregate_prefill, enable_summary_mlp

            pooling = AGGREGATE_TRIALS[trial['id']]
            architecture = f'{pooling}_item_heads'
            if pooling != 'avg':
                enable_summary_mlp(model, residual=pooling == 'avg_residual')
            initial_details.update(aggregate_head_count=2, raw_key_levels=(0, 1, 2, 3), pooling=pooling)
            history_cache, history_prefill = aggregate_cache, aggregate_prefill
    elif split_heads:
        from rhpr.gr.yambda_dual_attention import TRIALS as DUAL_TRIALS, serialise_attention

        architecture = 'parallel' if trial['id'] == DUAL_TRIALS[0] else 'serial'
        window_items, same_level = 1, True
        if architecture == 'serial':
            serialise_attention(model)
            torch.manual_seed(seed)
    else:
        window_items, same_level = PREFILL_ROUTES[trial['id']]
    initial = state_digest(dict(model.named_parameters()))
    route = dict(window_items=window_items, same_level=same_level, split_heads=split_heads, head_levels=head_levels)
    mask_builder = stage_mask
    if mask_builder is None and history_prefill is None and item_history_cache is None:
        mask_builder = partial(prefill_mask, **route)
    model.generate = partial(generate_next, model, mask_builder=mask_builder, history_prefill=history_prefill,
                             item_history_cache=item_history_cache, generation_readout=generation_readout)
    model.to('cuda:0')
    if 'finetune_checkpoint' in plan:
        zero_shot = evaluate(model, cases['validation'], index, config, output, 'zero-shot-validation')
        _write(output / 'zero-shot-validation.json', zero_shot)
        initial_details['zero_shot_validation'] = zero_shot
    if qformer_pilot:
        loss_fn = partial(item_training_loss, cache_history=item_history_cache)
    else:
        loss_fn = partial(training_loss, **route, history_cache=history_cache, history_mask=stage_mask,
                          readout=readout)
    if gpt2_pilot:
        from rhpr.gr.experiment import _event

        timings = gpt2.benchmark(model, cases, sids, window_tokens, loss_fn,
                                 sid_window=sid_window, sdpa_mode=sdpa_mode)
        if sid_window:
            simple_cache = partial(gpt2.history_cache, window_size=window_tokens)
            simple_loss = partial(training_loss, **route, history_cache=simple_cache, readout=readout)
            timings['simple_window_same_device'] = gpt2.benchmark(model, cases, sids, window_tokens, simple_loss)
        _write(output / 'benchmark.json', timings)
        initial_details['benchmark'] = timings
        _event('yambda_gpt2_window_benchmark', trial=trial['id'], **timings)
    resume = plan.get('resume_trials', {}).get(trial['id'])
    selection = _train_generator(model, root, index, {**config, 'active_trial': trial}, output, 'cuda:0',
                                 example_builder=lambda _, __, split: cases[split], loss_fn=loss_fn,
                                 resume_from=resume)
    epochs = config['training']['max_epochs']
    batch_size = config['training']['batch_size']
    expected_steps = epochs * ((len(cases['train'][1]) + batch_size - 1) // batch_size)
    if selection['training_epochs'] != epochs or selection['optimizer_updates'] + selection['amp_skipped_updates'] != expected_steps:
        raise ValueError('The experiment did not finish the matched epoch budget')
    curves = json.loads((output / 'training-curves.json').read_text())
    test = evaluate(model, cases['test'], index, config, output, 'test-best-predictions')
    if config.get('w8_gated_pilot') and not config.get('w8_merge_pilot'):
        from rhpr.gr.yambda_gated_attention import probe_readout_gates

        initial_details['readout_gate_probe'] = probe_readout_gates(model, cases['validation'], sids)
    initialization_group = architecture if transition_pilot or config.get('dual_attention_pilot') else 'pretrained_d4_101'
    if stage_pilot:
        initialization_group = 'matched_two_stage_d4'
    if wide_stage_pilot:
        initialization_group = f'd4_{len(stages)}_stages_{heads_per_stage}_heads'
    result = dict(trial=trial['id'], seed=seed, **initial_details,
                  initialization_group=initialization_group,
                  architecture=architecture, parameters=sum(x.numel() for x in model.parameters()),
                  initial_state_sha256=initial,
                  window_items=window_items, same_level_links=same_level, selection=selection, test=test,
                  best_checkpoint_sha256=file_sha256(output / 'generator-best.pt'),
                  warm_epoch_seconds=median(row['train_seconds'] for row in curves[1:]))
    _write(output / 'trial-result.json', result)
    return result


def summarize(results, output, baseline=None, matched_control=None):
    report = {'results': results}
    metrics = {f'{name}_{metric}': value for name, result in results.items() for metric, value in {
        'val_ndcg10': result['selection']['validation_ndcg10'],
        'test_ndcg10': result['test']['metrics']['ndcg@10'],
        'test_older_repeat_ndcg10': result['test']['cohorts']['older_repeat_only']['ndcg10'],
        'warm_epoch_seconds': result['warm_epoch_seconds'],
    }.items()}
    for name, result in results.items():
        if 'benchmark' in result:
            benchmark = result['benchmark']
            for key in ('prefill_fp16_ms', 'train_microbatch_forward_backward_fp16_ms'):
                metrics[f'{name}_{key}'] = benchmark[key]
                if 'simple_window_same_device' in benchmark:
                    metrics[f'{name}_simple_window_{key}'] = benchmark['simple_window_same_device'][key]
        if 'zero_shot_validation' in result:
            metrics[f'{name}_zero_shot_val_ndcg10'] = result['zero_shot_validation']['metrics']['ndcg@10']
        for group in ('older_familiar_transition', 'older_no_familiar_transition'):
            if group in result['test']['cohorts']:
                metrics[f'{name}_test_{group}_ndcg10'] = result['test']['cohorts'][group]['ndcg10']
    if baseline is not None:
        control = baseline['trial']
        report.update(control=matched_control or control, results={control: baseline, **results})
        if matched_control is not None:
            report['historical_reference'] = control
        warm_seconds = baseline.get('warm_epoch_seconds')
        if warm_seconds is None:
            warm_seconds = baseline['timing']['warm_epoch_median_seconds']
        metrics.update({f'{control}_val_ndcg10': baseline['selection']['validation_ndcg10'],
                        f'{control}_test_ndcg10': baseline['test']['metrics']['ndcg@10'],
                        f'{control}_warm_epoch_seconds': warm_seconds})
    _write(output / 'study-summary.json', report)
    return metrics
