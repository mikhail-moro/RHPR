"""LongT5-style causal blocks for the D4 historical cache."""
from functools import partial
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import torch
from torch.nn import functional as F


def history_visibility(queries, keys, start, length, sid_width, window, mode):
    """Visibility in the original sequence coordinates, including left padding."""
    lag = queries - keys
    visible = (keys >= start) & (keys < length) & (lag >= 0)
    if mode == 'token':
        visible = visible & (lag < window)
    elif mode == 'sid':
        item_lag = (queries - start - 2) // sid_width - (keys - start - 2) // sid_width
        local = torch.where(keys < start + 2, lag < window, item_lag < window // sid_width)
        visible = visible & local
    # Inactive query rows are discarded. Give them one finite entry for backward.
    return torch.where((queries >= start) & (queries < length), visible, lag == 0)


class HistoryPlan:
    def __init__(self, observed, attention, mode, window, block_width=None, sid_width=4):
        from rhpr.gr.yambda_flex_pilot import position_buckets

        if window < 1 or window % sid_width or (block_width is not None and block_width < 1):
            raise ValueError('Expected a positive whole-SID window and positive block width')
        self.batch, self.length = observed.shape
        self.block_width = block_width
        self.attention = attention
        device = observed.device
        start = (~observed.bool()).sum(dim=1)[:, None, None, None]
        positions = torch.arange(self.length, device=device)
        if block_width is None:
            query_pos, key_pos = positions[None, :, None], positions[None, None, :]
        else:
            blocks = (self.length + block_width - 1) // block_width
            block_starts = torch.arange(blocks, device=device)[:, None] * block_width
            queries = block_starts + torch.arange(block_width, device=device)
            lookback = max(block_width, window)
            keys = block_starts + torch.arange(-lookback, block_width, device=device)
            self.key_indices = keys.clamp(0, self.length - 1)
            query_pos, key_pos = queries[:, :, None], keys[:, None, :]
        self.visible = history_visibility(query_pos, key_pos, start, self.length, sid_width, window, mode)
        self.buckets = position_buckets(attention, key_pos - query_pos)

    def bind(self, backend, dropout=0.0, dtype=None):
        length, batch = self.length, self.batch
        bias = self.attention.relative_attention_bias(self.buckets).permute(0, 3, 1, 2)
        if dtype is not None:
            bias = bias.to(dtype)
        bias = bias.masked_fill(~self.visible.unsqueeze(2), float('-inf')).contiguous()
        # CUTLASS requires aligned strides for tensor biases with arbitrary lengths.
        key_width = bias.shape[-1]
        if key_width % 8:
            bias = F.pad(bias, (0, -key_width % 8))[..., :key_width]

        if self.block_width is None:
            return partial(attend, bias=bias[:, 0], backend=backend, dropout=dropout)

        _, blocks, heads, rows, columns = bias.shape
        bias = bias.reshape(batch * blocks, heads, rows, columns)
        key_indices = self.key_indices.flatten()

        def apply(query, key, value, *, scale):
            width = query.shape[-1]
            query = F.pad(query, (0, 0, 0, -length % rows))
            query = query.reshape(batch, heads, blocks, rows, width).transpose(1, 2)
            query = query.reshape(batch * blocks, heads, rows, width)

            def gather(tensor):
                selected = tensor.transpose(1, 2).index_select(1, key_indices)
                return selected.reshape(batch * blocks, columns, heads, width).transpose(1, 2)

            result = attend(query, gather(key), gather(value), scale=scale, bias=bias,
                            backend=backend, dropout=dropout)
            return result.reshape(batch, blocks, heads, rows, width).transpose(1, 2).reshape(
                batch, heads, blocks * rows, width
            )[:, :, :length]

        return apply


def attend(query, key, value, *, scale, bias, backend, dropout=0.0):
    bias = bias.to(query.dtype)
    if backend == 'eager':
        scores = torch.matmul(query, key.transpose(-2, -1))
        if scale != 1.0:
            scores = scores * scale
        scores = scores + bias
        weights = scores.softmax(dim=-1, dtype=torch.float32 if scores.dtype == torch.float16
                                 else scores.dtype).to(value.dtype)
        return torch.matmul(F.dropout(weights, p=dropout) if dropout else weights, value)
    if backend == 'xformers':
        from xformers.ops import MemoryEfficientAttentionCutlassOp, memory_efficient_attention

        return memory_efficient_attention(query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2),
                                          attn_bias=bias, scale=scale, p=dropout,
                                          op=MemoryEfficientAttentionCutlassOp).transpose(1, 2)
    if backend == 'efficient':
        from torch.nn.attention import SDPBackend, sdpa_kernel

        with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
            return F.scaled_dot_product_attention(query, key, value, attn_mask=bias, scale=scale, dropout_p=dropout)
    return F.scaled_dot_product_attention(query, key, value, attn_mask=bias, scale=scale, dropout_p=dropout)


def prefill(model, tape, observed, plan, backend):
    from rhpr.gr.yambda_flex_pilot import history_cache

    cache = history_cache(model, tape[:, :-1], plan.bind(backend))
    return model.decoder(sequence_embedding=tape[:, -1:], attention_mask=observed,
                         encoder_output=None, encoder_attention_mask=None,
                         use_cache=True, past_key_values=cache)


def native_prefill(model, tape, observed):
    hidden, cache = model.decoder(sequence_embedding=tape, attention_mask=observed,
                                  encoder_output=None, encoder_attention_mask=None,
                                  use_cache=True, past_key_values=None)
    return hidden[:, -1:], cache


def measure(calls, iterations, warmup):
    from statistics import median, quantiles

    times = {name: [] for name in calls}
    for iteration in range(warmup + iterations):
        routes = list(calls.items())
        rotate = iteration % len(routes)
        for name, call in routes[rotate:] + routes[:rotate]:
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start = perf_counter()
            begin.record()
            call()
            end.record()
            end.synchronize()
            if iteration >= warmup:
                times[name].append((begin.elapsed_time(end), (perf_counter() - start) * 1000))
    return {name: dict(
        gpu_p50_ms=median(x[0] for x in values),
        wall_p50_ms=median(x[1] for x in values),
        wall_p95_ms=quantiles([x[1] for x in values], n=20, method='inclusive')[18],
        samples_ms=values,
    ) for name, values in times.items()}


def operators(call):
    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.CPU]) as trace:
        call()
        torch.cuda.synchronize()
    return sorted(event.key for event in trace.key_averages()
                  if 'attention' in event.key or 'cutlass' in event.key)


def verify_prefill(model, tape, observed, routes, code_inputs):
    from rhpr.gr.ml1m_full_decoder import generate_next

    ref_hidden, cache = routes['sid_dense_mask'](model, tape, observed)
    # Cache contains projected tensors that will actually be read by beam search.
    reference = tuple((layer.keys, layer.values) for layer in cache.layers)
    del cache
    ref_ids, ref_scores = generate_next(model, *code_inputs, history_prefill=routes['sid_dense_mask'])
    comparisons = {}
    for name in ('sid_blocks_eager', 'sid_blocks_fused'):
        hidden, cache = routes[name](model, tape, observed)
        torch.testing.assert_close(hidden, ref_hidden, atol=0.04, rtol=0.04)
        errors = []
        for layer, tensors in zip(cache.layers, reference, strict=True):
            for actual, expected in zip((layer.keys, layer.values), tensors, strict=True):
                torch.testing.assert_close(actual, expected, atol=0.04, rtol=0.04)
                errors.append(float((actual - expected).abs().max()))
        ids, scores = generate_next(model, *code_inputs, history_prefill=routes[name])
        torch.testing.assert_close(scores, ref_scores, atol=0.03, rtol=0)
        # Close quantized beam scores can reorder paths. Compare the ID overlap too.
        overlap = (ids[:, :, None] == ref_ids[:, None, :]).all(dim=-1).any(dim=-1).float().mean()
        if overlap < 0.9:
            raise AssertionError(f'Excess beam path drift for {name}: {float(overlap):.3f}')
        comparisons[name] = dict(hidden_abs_max=float((hidden - ref_hidden).abs().max()),
                                 kv_abs_max=max(errors), beam_overlap=float(overlap),
                                 beam_score_abs_max=float((scores - ref_scores).abs().max()))
    return comparisons


def verify_gradients(model, device):
    attention = model.decoder.decoder.block[0].layer[0].SelfAttention
    # Use small, ragged, non-aligned shapes and a nonzero learned bias table.
    observed = torch.ones(2, 141, device=device, dtype=torch.bool)
    observed[1, :8] = False
    parameters = [torch.randn(2, attention.n_heads, 141, 16, device=device, dtype=torch.float32,
                              requires_grad=True) for _ in range(3)]
    biases = attention.relative_attention_bias.weight
    backends = [('sid', 'sdpa'), ('token', 'sdpa')]
    results = {}
    for mode, backend in backends:
        dense = HistoryPlan(observed, attention, mode, 32).bind(backend)(*parameters, scale=1.0)
        block = HistoryPlan(observed, attention, mode, 32, 32).bind('eager')(*parameters, scale=1.0)
        torch.testing.assert_close(block, dense, atol=2e-5, rtol=2e-4)
        inputs = [*parameters, biases]
        want = torch.autograd.grad(dense.square().mean(), inputs)
        got = torch.autograd.grad(block.square().mean(), inputs)
        for actual, expected in zip(got, want, strict=True):
            torch.testing.assert_close(actual, expected, atol=2e-6, rtol=1e-3)
        results[mode] = max(float((actual - expected).abs().max())
                            for actual, expected in zip(got, want, strict=True))
    return results


def run(config, output):
    from rhpr.gr.ml1m_window_tiger import prepare_window_runtime
    from rhpr.gr.study_parallel import worker_environment

    source = prepare_window_runtime(config, output)
    plan = output / 'blocked-prefill-plan.json'
    plan.write_text(json.dumps(dict(config=config, source=str(source), output=str(output))))
    # The Kaggle bootstrap imports legacy Transformers before the modern overlay is installed.
    env = worker_environment(config, {'device': 'cuda:0'})
    subprocess.run([sys.executable, '-u', '-m', 'rhpr.gr.yambda_blocked_prefill', str(plan)],
                   env=env, check=True)
    return json.loads((output / 'blocked-prefill-metrics.json').read_text())


def run_worker(plan):
    from importlib.metadata import PackageNotFoundError, version

    import numpy as np
    import transformers
    from rhpr.gr.ml1m_devices import check_worker
    from rhpr.gr.ml1m_full_decoder import build_full_decoder, embed_prefix, generate_next

    config, source, output = plan['config'], plan['source'], Path(plan['output'])
    check_worker(config, transformers.__version__)
    torch.set_num_threads(1)
    print(json.dumps(dict(phase='blocked_prefill_worker_ready', gpu=torch.cuda.get_device_name(),
                          torch=torch.__version__, transformers=transformers.__version__)), flush=True)
    device = 'cuda:0'
    generator = torch.Generator(device=device).manual_seed(config['seed'])
    catalogue = np.random.default_rng(config['seed']).choice(256**4, size=8192, replace=False)
    sids = (catalogue[:, None] >> np.arange(0, 32, 8)) % 256
    model = build_full_decoder(sids, config['generator'], config['seed'], source).eval().to(device)
    correctness = verify_gradients(model, device)
    model = model.half()
    attention = model.decoder.decoder.block[0].layer[0].SelfAttention
    backend = 'efficient'
    xformers_version = None
    try:
        version_found = version('xformers')
        test = torch.randn(1, 6, 32, 64, device=device, dtype=torch.float16)
        bias = torch.zeros(1, 6, 32, 32, device=device, dtype=test.dtype)
        attend(test, test, test, scale=1.0, bias=bias, backend='xformers')
        backend, xformers_version = 'xformers', version_found
    except (PackageNotFoundError, ImportError, AttributeError, OSError, RuntimeError, NotImplementedError, ValueError):
        pass
    spec = config['pilot']
    report = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, cuda=torch.version.cuda,
                  params=sum(param.numel() for param in model.parameters()), xformers=xformers_version,
                  transformers=transformers.__version__,
                  fused_dispatch=backend, fp32_grad_abs_max=correctness, cases={})
    print(json.dumps({key: value for key, value in report.items() if key != 'cases'}), flush=True)
    metrics = dict(params=report['params'], optimized_updates=0, fused_dispatch=backend)
    with torch.inference_mode():
        for batch in spec['batches']:
            ids = torch.tensor(sids, device=device)[torch.randint(
                len(sids), (batch, spec['history_tokens'] // 4), device=device, generator=generator)].flatten(1)
            code_inputs = (torch.ones_like(ids), ids, torch.arange(batch, device=device))
            tape, observed = embed_prefix(model, ids, code_inputs[0], code_inputs[2])
            full = HistoryPlan(observed[:, :-1], attention, 'sid', spec['window_tokens'])
            blocks = HistoryPlan(observed[:, :-1], attention, 'sid', spec['window_tokens'], spec['block_tokens'])
            routes = dict(sa_native=native_prefill,
                          sid_dense_mask=partial(prefill, plan=full, backend='sdpa'),
                          sid_blocks_eager=partial(prefill, plan=blocks, backend='eager'),
                          sid_blocks_fused=partial(prefill, plan=blocks, backend=backend))
            print(json.dumps(dict(phase='blocked_prefill_parity_started', batch=batch)), flush=True)
            parity = verify_prefill(model, tape, observed, routes, code_inputs)
            print(json.dumps(dict(phase='blocked_prefill_timing_started', batch=batch, parity=parity)), flush=True)
            prefill_calls = {name: partial(route, model, tape, observed) for name, route in routes.items()}
            end_to_end = {name: partial(generate_next, model, *code_inputs,
                                       history_prefill=None if name == 'sa_native' else route)
                          for name, route in routes.items()}
            timings = {scope: measure(calls, spec['iterations'], spec['warmup'])
                       for scope, calls in (('prefill', prefill_calls), ('beam_e2e', end_to_end))}
            profiles = {name: operators(call) for name, call in prefill_calls.items()}
            if not any('efficient_attention' in name or 'cutlass' in name.lower()
                       for name in profiles['sid_blocks_fused']):
                raise RuntimeError(f'Expected CUTLASS or ATen efficient attention, got {profiles}')
            for scope, results in timings.items():
                for name, row in results.items():
                    metrics[f'b{batch}_{scope}_{name}_ms'] = row['wall_p50_ms']
            report['cases'][str(batch)] = dict(timing=timings, operators=profiles, parity=parity)
            print(json.dumps(dict(batch=batch, parity=parity, metrics=metrics)), flush=True)
    (output / 'blocked-prefill-results.json').write_text(json.dumps(report, indent=2) + '\n')
    (output / 'blocked-prefill-metrics.json').write_text(json.dumps(metrics, indent=2) + '\n')


if __name__ == '__main__':
    run_worker(json.loads(Path(sys.argv[1]).read_text()))
