"""One-device D4 benchmark with the final validation-selected weights."""
from functools import partial
import gc
import json
from pathlib import Path
from statistics import median

import torch
from torch.nn import functional as F

from rhpr.gr.d4_window512 import eval_prefill, generate_without_cache, profile_reorders
from rhpr.gr.experiment import _event, _model_batch
from rhpr.gr.ml1m_full_decoder import build_full_decoder, generate_next
from rhpr.gr.pair_test import locate_parent
from rhpr.gr.study_parallel import atomic_json
from rhpr.gr.yambda_blocked_prefill import HistoryPlan, measure


def recompute_prefix(model, inputs, observed, boundary, window, *, unpadded=False):
    """Rebuild the entire stream per beam and SID step. No inter-layer KV storage."""
    stack = model.decoder.decoder
    attention = stack.block[0].layer[0].SelfAttention
    # All beams in the full-length cohort share the causal mask. Broadcasting
    # the dense bias avoids a redundant B*beam*heads*L*L allocation.
    mask = observed[:1] if unpadded and window is None else observed
    plan = HistoryPlan(mask[:, :boundary], attention, 'token' if window else 'dense',
                       window or 64, 64 if window else None, model.num_hierarchies)
    history = plan.bind('efficient' if window and inputs.is_cuda else 'sdpa')
    length = inputs.shape[1]
    positions = torch.arange(length, device=inputs.device)
    visible = (positions <= positions[boundary:, None]) & observed[:, None, :].bool()
    bias = attention.compute_bias(length - boundary, length, past_seen_tokens=boundary)
    bias = bias.masked_fill(~visible[:, None], float('-inf'))
    if length % 8:
        bias = F.pad(bias, (0, -length % 8))[..., :length]

    states = inputs
    for block in stack.block:
        layer = block.layer[0]
        attn = layer.SelfAttention
        normalized = layer.layer_norm(states)
        shape = (*states.shape[:2], attn.n_heads, attn.key_value_proj_dim)
        q, k, v = (proj(normalized).view(shape).transpose(1, 2) for proj in (attn.q, attn.k, attn.v))
        prefix = history(q[:, :, :boundary], k[:, :, :boundary], v[:, :, :boundary], scale=attn.scaling)
        suffix = F.scaled_dot_product_attention(q[:, :, boundary:], k, v, attn_mask=bias, scale=attn.scaling)
        context = torch.cat((prefix, suffix), dim=2).transpose(1, 2).reshape(*states.shape[:2], -1)
        states = block.layer[-1](states + attn.o(context))
        del q, k, v, prefix, suffix, context
    return stack.final_layer_norm(states)


def grid_checkpoints(config):
    sources = {}
    for parent in config['latency_profile']['parents']:
        root = locate_parent(parent)
        suite = json.loads((root / 'suite-results.json').read_text())['results']
        for name in parent['files']:
            if name.endswith('/generator-best.pt'):
                trial = Path(name).parent.name
                if trial in sources or suite[trial]['stopping_reason'] != 'early_stopping':
                    raise ValueError(f'Unexpected checkpoint selection for {trial}')
                sources[trial] = (root / name, suite[trial]['best_epoch'])
    if sources.keys() != {trial['id'] for trial in config['trials']}:
        raise ValueError('Missing or extra validation-selected models')
    return sources


def load_pair(trials, sources, config, index, width, source):
    models = {}
    for trial in trials:
        path, epoch = sources[trial['id']]
        state = torch.load(path, map_location='cpu', weights_only=False)
        if state['epoch'] != epoch or state['config']['attention_route'] != trial:
            raise ValueError(f'Wrong checkpoint at {path}')
        generator = {**config['generator'], 'codebook_size': width}
        model = build_full_decoder(index.sids, generator, trial['seed'], source)
        model.load_state_dict(state['model'])
        models[trial['id']] = model.eval()
    return models


def stage_times(call, mode, repeats):
    # Collect instrumented samples separately from the end-to-end benchmark.
    samples = []
    for _ in range(repeats):
        events = {}

        def mark(name):
            events[name] = torch.cuda.Event(enable_timing=True)
            events[name].record()

        mark('start')
        call(stage_probe=mark)
        mark('end')
        events['end'].synchronize()
        setup = events.get('cache_setup', events['first_selection'])
        samples.append(dict(
            prefill=events['start'].elapsed_time(events['prefill']),
            first_selection=events['prefill'].elapsed_time(events['first_selection']),
            cache_setup=events['first_selection'].elapsed_time(setup),
            decode=setup.elapsed_time(events['end']),
        ))
    result = {f'{name}_gpu_p50_ms': median(row[name] for row in samples) for name in samples[0]}
    if mode != 'uncached':
        result.update(profile_reorders(call, repeats, shared=mode == 'shared'))
    return result


def cache_bytes(model, mode, batch, length):
    # Logical K/V payload at the final level, including USER and BOS.
    if mode == 'uncached':
        return 0
    beam = model.top_k_for_generation
    positions = (length + 2) * (beam if mode == 'per_beam' else 1)
    positions += beam * (model.num_hierarchies - 1)
    stack = model.decoder.decoder
    projection = stack.block[0].layer[0].SelfAttention.k.weight
    return 2 * len(stack.block) * batch * positions * projection.shape[0] * projection.element_size()


def check_route(call, reference):
    ids, scores = call()
    expected_ids, expected_scores = reference
    if not torch.isfinite(scores).all():
        raise ValueError('Non-finite beam scores')
    return dict(mismatched_rank_slots=int((ids != expected_ids).any(-1).sum()),
                scores_close=torch.allclose(scores, expected_scores, rtol=1e-4, atol=0),
                max_score_error=float((scores - expected_scores).abs().max()))


def benchmark_pair(models, trials, batch, settings):
    args = [batch[key] for key in ('attention_mask_encoder', 'input_ids', 'user_id')]
    size, length = args[1].shape
    calls, rows = {}, {}
    rebuild = partial(recompute_prefix, unpadded=bool(args[0].all()))
    for trial in trials:
        model = models[trial['id']]
        prefill = partial(eval_prefill, window=trial['window'], tiled=trial['tiled_eval'])
        cached = partial(generate_next, model, *args, history_prefill=prefill)
        routes = dict(shared=partial(cached, shared_beam_cache=True), per_beam=cached,
                      uncached=partial(generate_without_cache, model, *args,
                                       window=trial['window'], recompute=rebuild))
        reference = routes['shared']()
        for mode, call in routes.items():
            name = f"{trial['id']}_b{size}_{mode}"
            row = rows[name] = dict(cache_kv_bytes=cache_bytes(model, mode, size, length))
            torch.cuda.synchronize()
            try:
                row.update(check_route(call, reference))
                torch.cuda.reset_peak_memory_stats()
                baseline = torch.cuda.memory_allocated()
                call()
                torch.cuda.synchronize()
                peak = torch.cuda.max_memory_allocated()
                row.update(peak_allocated_bytes=peak, extra_peak_bytes=peak - baseline)
                row.update(stage_times(call, mode, settings['stage_iterations']))
            except torch.cuda.OutOfMemoryError:
                row['status'] = 'oom'
                _event('d4_cache_oom', route=name)
            else:
                row['status'] = 'ok' if not row['mismatched_rank_slots'] and row['scores_close'] else 'parity_error'
                calls[name] = call
            if row['status'] == 'oom':
                gc.collect()
                torch.cuda.empty_cache()
        del reference
    # Rotate execution order across both methods and all fitting cache variants.
    timings = measure(calls, settings['iterations'], settings['warmup'])
    for name, stats in timings.items():
        seconds = sum(wall for gpu, wall in stats['samples_ms']) / 1000
        rows[name].update(stats, users_per_second=size * settings['iterations'] / seconds)
    return rows


@torch.inference_mode()
def run_grid(plan, dataset_input):
    config = plan['config']
    settings = config['latency_profile']
    sources = grid_checkpoints(config)
    report = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, precision='fp32',
                  beam_width=config['generator']['beam_width'], results={})
    output = Path(plan['output']) / 'inference-latency.json'
    for dataset in config['history_length_sweep']['case_sha256']:
        cases, index, width = dataset_input(dataset, plan)
        contexts, users, targets = cases['validation']
        for length in config['history_length_sweep']['history_tokens']:
            trials = [t for t in config['trials'] if t['dataset'] == dataset and t['history_tokens'] == length]
            models = load_pair(trials, sources, config, index, width, plan['source'])
            for model in models.values():
                model.cuda()
            for size in settings['batch_sizes']:
                _event('d4_cache_start', dataset=dataset, tokens=length, batch=size)
                batch = _model_batch(contexts[:size, -(length // index.sid_length):],
                                     users[:size], targets[:size], index.sids, 'cuda:0')
                rows = benchmark_pair(models, trials, batch, settings)
                report['results'].update(rows)
                atomic_json(output, report)
                for name, row in rows.items():
                    _event('d4_cache_complete', route=name, status=row['status'], ms=row.get('wall_p50_ms'))
            del models, model, batch
            gc.collect()
            torch.cuda.empty_cache()
        del cases, index
