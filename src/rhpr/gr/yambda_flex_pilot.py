"""Compare three attention implementations on the same frozen D4 history."""
import argparse
from functools import partial
import json
from pathlib import Path
from statistics import median
import subprocess
import sys
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from rhpr.gr.experiment import _event, _model_batch, _write
from rhpr.gr.ml1m_full_decoder import build_full_decoder, embed_prefix
from rhpr.gr.ml1m_window_tiger import SID_LEVELS, load_cases, prepare_window_runtime
from rhpr.gr.yambda_dual_attention import clamp_fp16
from rhpr.gr.yambda_prefill_finetune import prefill_mask

CHECKPOINT = 'trials/window8_d4_101/generator-best.pt'


def position_buckets(attention, relative):
    return attention._relative_position_bucket(
        relative, bidirectional=False,
        num_buckets=attention.relative_attention_num_buckets,
        max_distance=attention.relative_attention_max_distance,
    )


def flex_window(observed, attention, window_items, block_size, kernel, compile_mask):
    from torch.nn.attention.flex_attention import create_block_mask

    observed = observed.bool()
    length = observed.shape[-1]
    start = (~observed).sum(dim=-1)
    buckets = position_buckets(attention, -torch.arange(length, device=observed.device))
    weights = attention.relative_attention_bias.weight

    def window_mask(batch, head, query, key):
        lag = (query - 2) // SID_LEVELS - (key - 2) // SID_LEVELS
        special = (key == start[batch]) | (key == start[batch] + 1)
        return ((query < length) & (key < length) & (key <= query) &
                observed[batch, key.clamp(max=length - 1)] & ((lag < window_items) | special))

    def add_bias(score, batch, head, query, key):
        distance = (query - key).clamp(0, length - 1)
        return score + weights[buckets[distance], head]

    mask = create_block_mask(window_mask, len(observed), None, length, length,
                             device=str(observed.device), BLOCK_SIZE=block_size, _compile=compile_mask)
    return partial(kernel, score_mod=add_bias, block_mask=mask)


def sdpa_history(observed, attention, window_items):
    length = observed.shape[-1]
    positions = torch.arange(length, device=observed.device)
    relative = positions - positions[:, None]
    bias = attention.relative_attention_bias(position_buckets(attention, relative)).permute(2, 0, 1)[None]
    if window_items is None:
        visible = (relative <= 0)[None, None] & observed[:, None, None, :].bool()
    else:
        visible = prefill_mask(observed, length, window_items=window_items,
                               same_level=False, dense_boundary=False)
    return partial(F.scaled_dot_product_attention, attn_mask=bias.masked_fill(~visible, float('-inf')))


def history_cache(model, tape, attend):
    from transformers.cache_utils import DynamicCache

    stack = model.decoder.decoder
    cache = DynamicCache(config=stack.config)
    states = tape
    for layer_index, block in enumerate(stack.block):
        layer = block.layer[0]
        attention = layer.SelfAttention
        normalized = layer.layer_norm(states)
        shape = (*normalized.shape[:2], attention.n_heads, attention.key_value_proj_dim)
        query, key, value = (linear(normalized).view(shape).transpose(1, 2)
                             for linear in (attention.q, attention.k, attention.v))
        cache.update(key, value, layer_index)
        output = attend(query, key, value, scale=attention.scaling)
        output = output.transpose(1, 2).reshape(*states.shape[:2], -1)
        states = clamp_fp16(states + attention.o(output))
        states = clamp_fp16(block.layer[-1](states))
    return cache


def first_code_logits(model, tape, observed, cache):
    hidden, _ = model.decoder(sequence_embedding=tape[:, -1:], attention_mask=observed,
                              encoder_output=None, encoder_attention_mask=None,
                              use_cache=True, past_key_values=cache)
    return model.decoder.decoder_mlp[0](hidden[:, -1]).float()


def measure(call, warmup, iterations):
    for _ in range(warmup):
        call()
    torch.cuda.synchronize()
    elapsed = []
    for _ in range(iterations):
        start = perf_counter()
        call()
        torch.cuda.synchronize()
        elapsed.append((perf_counter() - start) * 1000)
    return median(elapsed)


def summarize_error(reference, actual):
    if not torch.isfinite(actual).all():
        raise ValueError('FlexAttention produced nonfinite logits')
    error = (reference - actual).abs()
    return {'max_logit_error': float(error.max()), 'mean_logit_error': float(error.mean()),
            'top1_agreement': float((reference.argmax(-1) == actual.argmax(-1)).float().mean())}


@torch.inference_mode()
def benchmark(model, batches, settings, output):
    from torch._dynamo.exc import BackendCompilerFailed, Unsupported
    from torch.nn.attention.flex_attention import flex_attention

    compiled = torch.compile(flex_attention, dynamic=False, fullgraph=True)
    stack = model.decoder.decoder
    first = stack.block[0].layer[0].SelfAttention
    window_items = settings['window_items']
    warmup, iterations = settings['warmup'], settings['iterations']
    report = {'device': torch.cuda.get_device_name(), 'capability': torch.cuda.get_device_capability(),
              'torch': torch.__version__, 'cuda': torch.version.cuda, 'dtype': 'fp16', 'batches': {}}
    metrics = {}
    for size, batch in batches.items():
        tape, observed = embed_prefix(model, batch['input_ids'], batch['attention_mask_encoder'], batch['user_id'])
        history, history_observed = tape[:, :-1], observed[:, :-1]
        dense = sdpa_history(history_observed, first, None)
        masked = sdpa_history(history_observed, first, window_items)
        reference = first_code_logits(model, tape, observed, history_cache(model, history, masked))
        native_mask = prefill_mask(observed, observed.shape[-1], window_items=window_items, same_level=False)
        native, _ = model.decoder(sequence_embedding=tape, attention_mask=native_mask,
                                  encoder_output=None, encoder_attention_mask=None,
                                  use_cache=True, past_key_values=None)
        native = model.decoder.decoder_mlp[0](native[:, -1]).float()
        torch.testing.assert_close(reference, native, atol=0.04, rtol=0.015)
        result = {
            'sequence_positions': history.shape[1],
            'dense_sdpa_ms': measure(lambda: history_cache(model, history, dense), warmup, iterations),
            'window_sdpa_ms': measure(lambda: history_cache(model, history, masked), warmup, iterations),
            'sdpa_mask_ms': measure(lambda: sdpa_history(history_observed, first, window_items), warmup, iterations),
        }
        try:
            prepare = partial(flex_window, history_observed, first, window_items,
                              settings['block_size'], compiled, True)
            start = perf_counter()
            attend = prepare()
            prediction = first_code_logits(model, tape, observed, history_cache(model, history, attend))
            torch.cuda.synchronize()
            result['flex_first_call_seconds'] = perf_counter() - start
            result.update(summarize_error(reference, prediction))
            result['flex_parity'] = bool(torch.allclose(reference, prediction, atol=0.04, rtol=0.015))
            result['window_flex_ms'] = measure(lambda: history_cache(model, history, attend), warmup, iterations)
            result['flex_mask_ms'] = measure(prepare, warmup, iterations)
            result['flex_status'] = 'ok' if result['flex_parity'] else 'parity_failed'
        except (RuntimeError, NotImplementedError, BackendCompilerFailed, Unsupported) as error:
            result.update(flex_status='runtime_failed', error_type=type(error).__name__, error=str(error))
        report['batches'][str(size)] = result
        metrics.update({f'batch{size}_{key}': value for key, value in result.items() if key != 'error'})
        _write(output / 'prefill-benchmark.json', report)
        _event('yambda_flex_prefill_batch', batch=size, **{k:v for k,v in result.items() if k != 'error'})
    return metrics


def run(config, output):
    from rhpr.gr.pair_test import locate_parent
    from rhpr.gr.study_parallel import worker_environment

    parent = locate_parent(config['frozen_parent'])
    weights = locate_parent(config['weight_parent']) / CHECKPOINT
    source = prepare_window_runtime(config, output)
    plan = output / 'prefill-plan.json'
    _write(plan, {'config': config, 'parent': str(parent), 'weights': str(weights),
                  'source': str(source), 'output': str(output)})
    # The offline bootstrap imports legacy Transformers in this process.
    # A fresh interpreter selects the modern overlay before importing GRID.
    env = worker_environment(config, {'device': 'cuda:0'})
    subprocess.run([sys.executable, '-u', '-m', 'rhpr.gr.yambda_flex_pilot', str(plan)],
                   env=env, check=True)
    return json.loads((output / 'prefill-metrics.json').read_text())


def run_worker(plan):
    import transformers
    from rhpr.gr.ml1m_devices import check_worker

    config = plan['config']
    check_worker(config, transformers.__version__)
    torch.set_num_threads(1)
    parent = Path(plan['parent'])
    index = np.load(parent / 'frozen-indexes/items-42.npy', allow_pickle=False)
    cases = load_cases(parent, config)['validation']
    settings = config['pilot']
    count = max(settings['batch_sizes'])
    rows = np.random.default_rng(settings['sample_seed']).choice(len(cases[1]), size=count, replace=False)
    batches = {size: _model_batch(*(array[rows[:size]] for array in cases), index, 'cuda:0')
               for size in settings['batch_sizes']}
    model = build_full_decoder(index, config['generator'], config['seed'], plan['source'])
    checkpoint = torch.load(plan['weights'], map_location='cpu', weights_only=True)
    if checkpoint['epoch'] != 10:
        raise ValueError('Expected the selected W8 checkpoint at epoch 10')
    model.load_state_dict(checkpoint['model'], strict=True)
    model.eval().to(device='cuda:0', dtype=torch.float16)
    _event('yambda_flex_prefill_start', device=torch.cuda.get_device_name(), cases=count,
           transformers=transformers.__version__)
    output = Path(plan['output'])
    metrics = benchmark(model, batches, settings, output)
    _write(output / 'prefill-metrics.json', {'validation_histories': count, 'train_updates': 0, **metrics})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('plan', type=Path)
    run_worker(json.loads(parser.parse_args().plan.read_text()))
