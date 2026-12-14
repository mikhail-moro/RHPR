"""Profile the same grouped D4 objective with dense and tiled history attention."""
from functools import partial
import json
from pathlib import Path
from statistics import median
import subprocess
import sys
from time import perf_counter
from weakref import WeakMethod

import numpy as np
import torch

from rhpr.gr.experiment import _autocast, _event, _model_batch, _write
from rhpr.gr.ml1m_full_decoder import build_full_decoder, embed_prefix, generate_next
from rhpr.gr.yambda_blocked_prefill import HistoryPlan, prefill
from rhpr.gr.yambda_dual_attention import clamp_fp16
from rhpr.gr.yambda_prefill_finetune import sid_loss, target_states


def enable_history_conv(model, window):
    for block in model.decoder.decoder.block[:-1]:
        attention = block.layer[0].SelfAttention
        channels = attention.n_heads * attention.key_value_proj_dim
        block.history_conv = torch.nn.Conv1d(channels, channels, window, groups=channels, bias=False)
        torch.nn.init.constant_(block.history_conv.weight, 1 / window)


def history_cache(model, tape, observed, *, window, tiled, method='token'):
    from transformers.cache_utils import DynamicCache

    stack = model.decoder.decoder
    attention = stack.block[0].layer[0].SelfAttention
    if method != 'conv':
        plan = HistoryPlan(observed, attention, method if window else 'dense', window or 64,
                           64 if tiled else None, sid_width=model.num_hierarchies)
    cache = DynamicCache(config=stack.config)
    states = stack.dropout(tape)
    for k, block in enumerate(stack.block):
        layer = block.layer[0]
        attention = layer.SelfAttention
        normalized = layer.layer_norm(states)
        shape = (*normalized.shape[:2], attention.n_heads, attention.key_value_proj_dim)
        key = attention.k(normalized).view(shape).transpose(1, 2)
        values = attention.v(normalized)
        value = values.view(shape).transpose(1, 2)
        cache.update(key, value, k)
        # No later cached layer consumes the final history states.
        if k == len(stack.block) - 1 and (method == 'conv' or not model.training):
            break
        if method == 'conv':
            source = (values * observed.bool().unsqueeze(-1)).transpose(1, 2)
            mixed = block.history_conv(torch.nn.functional.pad(source, (window - 1, 0))).transpose(1, 2)
        else:
            query = attention.q(normalized).view(shape).transpose(1, 2)
            if k == 0:
                dropout = attention.dropout if model.training else 0.0
                attend = plan.bind('efficient' if tiled and tape.is_cuda else 'sdpa',
                                   dropout=dropout, dtype=query.dtype)
            output = attend(query, key, value, scale=attention.scaling)
            mixed = output.transpose(1, 2).reshape(*states.shape[:2], -1)
        delta = attention.o(mixed)
        states = clamp_fp16(states + layer.dropout(delta))
        states = clamp_fp16(block.layer[-1](states))
    return cache


def train_loss(model, batch, *, window, tiled, method='token'):
    cache = partial(history_cache, window=window, tiled=tiled, method=method)
    states = target_states(model, batch, window_items=0, same_level=False, history_cache=cache)
    return sid_loss(model, states, batch['future_ids'])


def eval_prefill(model, tape, observed, *, window, tiled, method='token', cache_only=False):
    if cache_only or method == 'conv':
        cache = history_cache(model, tape[:, :-1], observed[:, :-1], window=window, tiled=tiled, method=method)
        return model.decoder(sequence_embedding=tape[:, -1:], attention_mask=observed,
                             encoder_output=None, encoder_attention_mask=None,
                             use_cache=True, past_key_values=cache)
    attention = model.decoder.decoder.block[0].layer[0].SelfAttention
    plan = HistoryPlan(observed[:, :-1], attention, method if window else 'dense', window or 64,
                       64 if tiled else None, sid_width=model.num_hierarchies)
    return prefill(model, tape, observed, plan, 'efficient' if tiled and tape.is_cuda else 'sdpa')


def configure_prediction(model, window, tiled, *, shared_beam_cache=False, method='token'):
    model.generate = partial(generate_next, model, shared_beam_cache=shared_beam_cache,
                             history_prefill=partial(eval_prefill, window=window, tiled=tiled, method=method))


def with_peak_memory(calls, timings, device):
    for name, call in calls.items():
        torch.cuda.synchronize(device)
        baseline = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
        call()
        torch.cuda.synchronize(device)
        peak = torch.cuda.max_memory_allocated(device)
        timings[name].update(peak_allocated_bytes=peak, extra_peak_bytes=peak - baseline)
    return timings


def generate_without_cache(model, observed, codes, users, *, window, recompute=None, stage_probe=None):
    """Recompute every surviving beam with the same logical attention mask."""
    tape, mask = embed_prefix(model, codes, observed, users)
    batch_size, history_length, _ = tape.shape
    beam = model.top_k_for_generation
    first_readout = history_length - 1
    embedding = model.get_embedding_table('decoder')
    ids = scores = None
    for level, head in enumerate(model.decoder.decoder_mlp):
        if level:
            if level == 1:
                tape = tape.repeat_interleave(beam, dim=0)
                mask = mask.repeat_interleave(beam, dim=0)
            level_offsets = torch.arange(level, device=codes.device) * model.num_embeddings_per_hierarchy
            suffix = embedding(ids.reshape(batch_size * beam, level) + level_offsets)
            inputs = torch.cat((tape, suffix), dim=1)
            observed = torch.nn.functional.pad(mask, (0, level), value=1)
        else:
            inputs, observed = tape, mask
        if recompute is not None:
            hidden = recompute(model, inputs, observed, first_readout, window)
        else:
            route = observed
            if window is not None:
                positions = torch.arange(inputs.shape[1], device=codes.device)
                lag = positions[:, None] - positions
                allowed = (lag >= 0) & ((lag < window) | (positions[:, None] >= first_readout))
                route = allowed & observed[:, None, None, :].bool()
            hidden = model.decoder(sequence_embedding=inputs, attention_mask=route, encoder_output=None,
                                   encoder_attention_mask=None, use_cache=False, past_key_values=None)
        if stage_probe and level == 0:
            stage_probe('prefill')
        ids, scores, _ = model._beam_search_one_step(head(hidden[:, -1]), ids, scores, None, level, batch_size)
        if stage_probe and level == 0:
            stage_probe('first_selection')
    return ids, scores


def profile_reorders(call, repeats, *, shared):
    expand_ms, selection_ms = [], []
    for _ in range(repeats):
        events = []

        def probe(reorder):
            # The cache owns this wrapper. A strong bound method would keep
            # every expanded cache alive until the cyclic GC runs.
            reorder_ref = WeakMethod(reorder)

            def timed(indices):
                begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                begin.record()
                reorder_ref()(indices)
                end.record()
                events.append((begin, end))
            return timed

        call(reorder_probe=probe)
        torch.cuda.synchronize()
        durations = [begin.elapsed_time(end) for begin, end in events]
        expand_ms.append(0.0 if shared else durations.pop(0))
        selection_ms.append(sum(durations))
    return dict(expand_gpu_p50_ms=median(expand_ms), reorder_gpu_p50_ms=median(selection_ms))


def assert_beam_parity(actual, expected, route, batch_size):
    try:
        torch.testing.assert_close(actual[0], expected[0], rtol=0, atol=0)
        torch.testing.assert_close(actual[1], expected[1], rtol=1e-4, atol=0)
    except AssertionError as error:
        raise RuntimeError(f'{route} changed the output at batch size {batch_size}') from error


@torch.inference_mode()
def benchmark_inference(model, examples, sids, settings, *, on_batch=None):
    from rhpr.gr.yambda_blocked_prefill import measure

    device = next(model.parameters()).device
    model.eval()
    results = {}
    for batch_size in settings['batch_sizes']:
        batch = _model_batch(*(array[:batch_size] for array in examples), sids, device)
        codes = batch['input_ids']
        observed = batch['attention_mask_encoder']
        users = batch['user_id']
        tape, mask = embed_prefix(model, codes, observed, users)
        prefills, beams = {}, {}
        uncached = batch_size in settings.get('uncached_batch_sizes', [])
        for window in settings['windows']:
            route = f'w{window}' if window is not None else 'sa'
            prefill_fn = partial(eval_prefill, window=window, tiled=window is not None)
            prefills[route] = partial(prefill_fn, model, tape, mask)
            beams[route] = partial(generate_next, model, observed, codes, users, history_prefill=prefill_fn)
            ids, scores = beams[route]()
            if ids.shape != (batch_size, model.top_k_for_generation, model.num_hierarchies) or not torch.isfinite(scores).all():
                raise RuntimeError(f'Invalid beam output for {route} at batch size {batch_size}')
            shared_route = f'{route}_shared'
            beams[shared_route] = partial(beams[route], shared_beam_cache=True)
            assert_beam_parity(beams[shared_route](), (ids, scores), shared_route, batch_size)
            if uncached:
                uncached_route = f'{route}_uncached'
                beams[uncached_route] = partial(generate_without_cache, model, observed, codes, users, window=window)
                assert_beam_parity(beams[uncached_route](), (ids, scores), uncached_route, batch_size)
        timings = (settings['iterations'], settings['warmup'])
        results[str(batch_size)] = {
            stage: with_peak_memory(calls, measure(calls, *timings), device)
            for stage, calls in (('prefill', prefills), ('beam', beams))
        }
        if repeats := settings.get('reorder_iterations', 0):
            for name, call in beams.items():
                if not name.endswith('_uncached'):
                    results[str(batch_size)]['beam'][name].update(
                        profile_reorders(call, repeats, shared=name.endswith('_shared')))
        if on_batch is not None:
            on_batch(batch_size, results[str(batch_size)])
    return results


def relative_error(actual, reference):
    return float((actual.float()-reference.float()).norm() / reference.float().norm().clamp_min(1e-10))


def verify_backward(model, batch, *, precision, threshold, windows=(32, 64)):
    """Compare complete model gradients, including T5 bias and SID heads, without dropout."""
    params = dict(model.named_parameters())
    comparisons = {}
    model.eval()
    for window in windows:
        losses, gradients = [], []
        for tiled in (False, True):
            with _autocast(precision, str(batch['input_ids'].device)):
                loss = train_loss(model, batch, window=window, tiled=tiled)
            grads = torch.autograd.grad(loss, tuple(params.values()), allow_unused=True)
            losses.append(float(loss.detach()))
            gradients.append(grads)
        errors = {}
        for (name, _), dense, blocked in zip(params.items(), *gradients, strict=True):
            if dense is None and blocked is None:
                continue
            if dense is None or blocked is None or not torch.isfinite(blocked).all():
                raise RuntimeError(f'Invalid backward for {name} with window {window}')
            errors[name] = relative_error(blocked, dense)
        bias = [error for name, error in errors.items() if 'relative_attention_bias' in name]
        qkv = [error for name, error in errors.items() if name.endswith(('.q.weight', '.k.weight', '.v.weight'))]
        if not bias or not qkv or max(errors.values()) > threshold or abs(losses[0]-losses[1]) > 0.03:
            worst = max(errors, key=errors.get)
            raise RuntimeError(f'Window {window} backward mismatch at {worst}: {errors[worst]:.6g}; losses {losses}')
        comparisons[str(window)] = dict(loss_dense=losses[0], loss_tiled=losses[1],
                                        max_parameter_relative_error=max(errors.values()),
                                        bias_relative_error=max(bias), qkv_relative_error=max(qkv))
    return comparisons


def synthetic_catalogue(levels, codebook_size):
    rng = np.random.default_rng(42)
    rows = rng.integers(0, codebook_size, size=(8192, levels), dtype=np.int16)
    return np.unique(rows, axis=0).astype(np.int32)


def synthetic_batches(sids, rows, history_tokens, device):
    rng = np.random.default_rng(101)
    history_items = history_tokens // sids.shape[1]
    contexts = rng.integers(0, len(sids), size=(rows, history_items))
    targets = rng.integers(0, len(sids), size=(rows, 8))
    # Exercise aligned histories and left padding without changing the nominal batch width.
    contexts[1::4,:2] = -1
    users = np.arange(rows)
    train = contexts[:, :history_items-7], users, targets
    evaluation = contexts, users, targets[:, 0]
    return _model_batch(*train, sids, device), _model_batch(*evaluation, sids, device)


def optimizer_benchmark(model, batch, window, tiled, settings):
    from rhpr.gr.yambda_flex_pilot import measure

    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003, weight_decay=0.0001)
    scaler = torch.amp.GradScaler('cuda', init_scale=1024)
    backward_finite = []
    accumulation = settings['accumulation']

    def step():
        optimizer.zero_grad(set_to_none=True)
        for _ in range(accumulation):
            with _autocast('fp16', 'cuda:0'):
                loss = train_loss(model, batch, window=window, tiled=tiled)
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite D4 profiling loss')
            scaler.scale(loss / accumulation).backward()
        scaler.unscale_(optimizer)
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        backward_finite.append(bool(torch.isfinite(norm)))
        scaler.step(optimizer)
        scaler.update()

    torch.cuda.reset_peak_memory_stats()
    ms = measure(step, settings['warmup'], settings['iterations'])
    skips = sum(not ok for ok in backward_finite[settings['warmup']:])
    if skips:
        raise FloatingPointError(f'{skips} nonfinite timed AMP updates')
    return dict(optimizer_step_ms=ms, timed_amp_skips=skips, training_peak_bytes=torch.cuda.max_memory_allocated())


def benchmark(model, batches, settings):
    from rhpr.gr.yambda_flex_pilot import measure

    train, evaluation = batches
    params = {name: v.cpu().clone() for name, v in model.state_dict().items()}
    report = {}
    ref_results = {}
    for name, window, tiled in (
        ('sa', None, False), ('w32_mask', 32, False), ('w32_tiled', 32, True),
        ('w64_mask', 64, False), ('w64_tiled', 64, True),
    ):
        model.load_state_dict(params)
        torch.manual_seed(101)
        stats = optimizer_benchmark(model, train, window, tiled, settings)
        model.load_state_dict(params)
        model.eval()
        configure_prediction(model, window, tiled)
        eval_args = dict(attention_mask=evaluation['attention_mask_encoder'], input_ids=evaluation['input_ids'],
                         user_id=evaluation['user_id'])
        with torch.inference_mode():
            # Match the established FP32 evaluation, including beam search and 4 or 8 SID levels.
            ids, scores = model.generate(**eval_args)
            if ids.shape[-1] != model.num_hierarchies or not torch.isfinite(scores).all():
                raise RuntimeError('Invalid SID generation in profiler')
            stats['fp32_beam_ms'] = measure(lambda: model.generate(**eval_args), 3, 10)
            if window:
                if not tiled:
                    ref_results[window] = ids
                else:
                    ref = ref_results.pop(window)
                    overlap = float((ids[:, :, None] == ref[:, None, :]).all(-1).any(-1).float().mean())
                    if overlap < 0.99:
                        raise ValueError(f'FP32 beam path mismatch: {overlap}')
                    stats['beam_overlap'] = overlap
        report[name] = stats
        _event('d4_window512_profile_variant', levels=model.num_hierarchies, route=name, **stats)
    return report


def run(config, output):
    from rhpr.gr.ml1m_window_tiger import prepare_window_runtime
    from rhpr.gr.study_parallel import worker_environment

    source = prepare_window_runtime(config, output)
    plan = output / 'window512-plan.json'
    _write(plan, dict(config=config, source=str(source), output=str(output)))
    env = worker_environment(config, {'device': 'cuda:0'})
    subprocess.run([sys.executable, '-u', '-m', 'rhpr.gr.d4_window512', str(plan)], env=env, check=True)
    return json.loads((output / 'window512-metrics.json').read_text())


def run_worker(plan):
    import transformers
    from rhpr.gr.ml1m_devices import check_worker

    config, output = plan['config'], Path(plan['output'])
    check_worker(config, transformers.__version__)
    torch.set_num_threads(1)
    settings = config['profile']
    if settings.get('history_lengths'):
        return profile_long_histories(config, plan['source'], output)
    report = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, history_tokens=512,
                  seed=config['seed'], batch_size=settings['physical_batch_size'],
                  accumulation=settings['accumulation'], cases={})
    metrics = {}
    for levels in (4, 8):
        codebook = 256 if levels == 4 else 512
        sids = synthetic_catalogue(levels, codebook)
        model = build_full_decoder(sids, {**config['generator'], 'codebook_size':codebook},
                                   config['seed'], plan['source']).cuda()
        batches = synthetic_batches(sids, settings['physical_batch_size'], 512, 'cuda:0')
        check_batch = {key: value[:2] for key, value in batches[0].items()}
        _event('d4_window512_verify_backward', levels=levels)
        start = perf_counter()
        parity = verify_backward(model, check_batch, precision='fp16', threshold=0.04)
        _event('d4_window512_backward_passed', levels=levels, seconds=perf_counter()-start, parity=parity)
        results = benchmark(model, batches, settings)
        report['cases'][str(levels)] = dict(parity=parity, variants=results)
        for name, stats in results.items():
            for metric, value in stats.items():
                metrics[f'l{levels}_{name}_{metric}'] = value
        _write(output / 'window512-profile.json', report)
        del model
    _write(output / 'window512-metrics.json', metrics)


def profile_long_histories(config, source, output):
    import gc

    settings = config['profile']
    report = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, cases={})
    metrics = {}
    for levels in (4, 8):
        sids = synthetic_catalogue(levels, 256 if levels == 4 else 512)
        for length in settings['history_lengths']:
            for name, window, tiled in (('sa', None, False), ('swa', levels * 4, True)):
                key = f'l{levels}_n{length}_{name}'
                attempts = []
                for batch_size in settings['physical_batch_sizes']:
                    model = batch = None
                    try:
                        model = build_full_decoder(sids, {**config['generator'],
                            'codebook_size': 256 if levels == 4 else 512}, config['seed'], source).cuda()
                        batch, _ = synthetic_batches(sids, batch_size, length, 'cuda:0')
                        timing = optimizer_benchmark(model, batch, window, tiled,
                            dict(accumulation=1, warmup=settings['warmup'], iterations=settings['iterations']))
                        timing.update(physical_batch_size=batch_size, attempted_batch_sizes=attempts)
                        report['cases'][key] = timing
                        for field in ('physical_batch_size', 'optimizer_step_ms', 'training_peak_bytes'):
                            metrics[f'{key}_{field}'] = timing[field]
                        _event('d4_long_history_profile', levels=levels, history_tokens=length,
                               route=name, **timing)
                        break
                    except torch.cuda.OutOfMemoryError:
                        attempts.append(batch_size)
                        _event('d4_long_history_oom', levels=levels, history_tokens=length,
                               route=name, physical_batch_size=batch_size)
                    finally:
                        del model, batch
                        gc.collect()
                        torch.cuda.empty_cache()
                else:
                    raise RuntimeError(f'No physical batch fits for {key}')
                _write(output / 'long-history-profile.json', report)
                _write(output / 'window512-metrics.json', metrics)


if __name__ == '__main__':
    run_worker(json.loads(Path(sys.argv[1]).read_text()))
