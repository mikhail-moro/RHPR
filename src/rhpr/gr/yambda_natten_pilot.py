"""T4 attention benchmark for D4-shaped inputs without positional bias."""
from functools import partial
from pathlib import Path
import subprocess
import sys

import torch
from torch.nn import functional as F

from rhpr.gr.data import file_sha256
from rhpr.gr.experiment import _event, _write
from rhpr.gr.ml1m_window_tiger import SID_LEVELS
from rhpr.gr.yambda_flex_pilot import measure
from rhpr.gr.yambda_transition_conv import attend_packed_window, packed_window

SPECIALS = 2


class NoPositionBias:
    relative_attention_num_buckets = 1
    relative_attention_max_distance = 128

    @staticmethod
    def _relative_position_bucket(relative, **_):
        return torch.zeros_like(relative)

    def relative_attention_bias(self, buckets):
        return torch.zeros((*buckets.shape, self.heads), device=buckets.device, dtype=torch.float16)

    def __init__(self, heads):
        self.heads = heads


def visibility(items, window_items, device):
    query = torch.arange(items * SID_LEVELS, device=device)[:, None]
    key = torch.arange(-SPECIALS, items * SID_LEVELS, device=device)
    causal = key <= query
    local = (query // SID_LEVELS - key // SID_LEVELS < window_items) | (key < 0)
    return causal, causal & local, causal & (local | (query % SID_LEVELS == key % SID_LEVELS))


def reference(q, k, v, mask):
    return F.scaled_dot_product_attention(
        q[:, SPECIALS:].transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
        attn_mask=mask, scale=1.0).transpose(1, 2)


def dense_sdpa(q, k, v):
    return F.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
        is_causal=True, scale=1.0).transpose(1, 2)[:, SPECIALS:]


def natten_window(natten, q, k, v, window_items, *, return_lse=False):
    return natten.na1d(
        q[:, SPECIALS:].contiguous(), k[:, SPECIALS:].contiguous(), v[:, SPECIALS:].contiguous(),
        kernel_size=window_items * SID_LEVELS, stride=SID_LEVELS, is_causal=True, scale=1.0,
        additional_keys=k[:, :SPECIALS].contiguous(), additional_values=v[:, :SPECIALS].contiguous(),
        backend='cutlass-fna', attention_kwargs={'backend': 'cutlass-fmha'}, return_lse=return_lse)


def natten_union(natten, q, k, v, window_items):
    local, local_lse = natten_window(natten, q, k, v, window_items, return_lse=True)
    batch, positions, heads, dim = q.shape
    items = (positions - SPECIALS) // SID_LEVELS
    group = (batch, items, SID_LEVELS * heads, dim)
    # Shift queries by W items. A causal FMHA over each level then sees exactly
    # the matching levels of earlier items outside the local window.
    query = q[:, SPECIALS:].reshape(group)[:, window_items:].contiguous()
    key = k[:, SPECIALS:].reshape(group)[:, :-window_items].contiguous()
    value = v[:, SPECIALS:].reshape(group)[:, :-window_items].contiguous()
    old, old_lse = natten.attention(
        query, key, value, is_causal=True, scale=1.0, backend='cutlass-fmha', return_lse=True)
    prefix = window_items * SID_LEVELS
    old = old.reshape(batch, -1, heads, dim).float()
    old_lse = old_lse.reshape(batch, -1, heads)
    tail = local[:, prefix:].float()
    old_weight = (old_lse - local_lse[:, prefix:]).sigmoid().unsqueeze(-1)
    return torch.cat((local[:, :prefix], (tail + (old - tail) * old_weight).to(local.dtype)), dim=1)


def error_ratio(actual, expected):
    difference = actual.float() - expected.float()
    return (difference.norm() / expected.float().norm().clamp_min(1e-12)).item()


def profile(call, inputs, upstream, expected, warmup, iterations, backward):
    with torch.no_grad():
        actual = call(*inputs)
        error = error_ratio(actual, expected)
        if not torch.isfinite(actual).all() or error > 0.005:
            raise ValueError(f'Forward differs from the dense reference: {error}')
        result = {
            'forward_relative_l2': error,
            'forward_ms': measure(lambda: call(*inputs), warmup, iterations),
        }
    if backward is None:
        return result

    def train_step():
        return torch.autograd.grad(call(*inputs), inputs, upstream)

    try:
        actual_gradients = train_step()
        errors = [error_ratio(grad, ref) for grad, ref in zip(actual_gradients, backward, strict=True)]
        if any(not torch.isfinite(grad).all() for grad in actual_gradients) or max(errors) > 0.02:
            raise ValueError(f'Gradients differ from the dense reference: {errors}')
        result['backward_relative_l2'] = dict(zip(('q', 'k', 'v'), errors, strict=True))
        result['forward_backward_ms'] = measure(train_step, warmup, iterations)
    except (RuntimeError, ValueError, NotImplementedError) as error:
        result['backward_error'] = str(error)
    return result


def benchmark(natten, settings, output, seed):
    items, heads, dim, window_items = (settings[name] for name in
                                      ('items', 'heads', 'head_dim', 'window_items'))
    warmup, iterations = settings['warmup'], settings['iterations']
    device = 'cuda:0'
    masks = visibility(items, window_items, device)
    report = {
        'gpu': torch.cuda.get_device_name(), 'capability': torch.cuda.get_device_capability(),
        'torch': torch.__version__, 'cuda': torch.version.cuda, 'natten': natten.__version__,
        'dtype': 'fp16', 'scale': 1.0, 'position_bias': False, 'dropout': 0.0,
        'items': items, 'levels': SID_LEVELS, 'heads': heads, 'head_dim': dim,
        'attention_links_per_head': dict(zip(
            ('dense', 'w4', 'w4_level_union'), (mask.sum().item() for mask in masks), strict=True)),
        'batches': {},
    }
    rng = torch.Generator(device=device).manual_seed(seed)
    metrics = {'train_updates': 0}
    for size in settings['batch_sizes']:
        shape = (size, items * SID_LEVELS + SPECIALS, heads, dim)
        inputs = tuple(torch.randn(shape, generator=rng, device=device, dtype=torch.float16)
                       .mul_(0.35).requires_grad_() for _ in range(3))
        upstream = torch.randn((size, shape[1] - SPECIALS, heads, dim),
                               generator=rng, device=device, dtype=torch.float16)
        observed = torch.ones(shape[:2], device=device, dtype=torch.bool)
        keys, bias, _, padding = packed_window(observed, NoPositionBias(heads), window_items)

        results = report['batches'][str(size)] = {}
        reference_inputs = tuple(value.detach().float().requires_grad_() for value in inputs)
        references = []
        for mask in masks:
            expected = reference(*reference_inputs, mask)
            gradients = torch.autograd.grad(expected, reference_inputs, upstream.float())
            references.append((expected.detach(), gradients))
        union_mask = torch.zeros_like(masks[2], dtype=torch.float16).masked_fill(~masks[2], float('-inf'))
        columns = union_mask.shape[-1]
        union_mask = F.pad(union_mask, (0, -columns % 8))[..., :columns]
        variants = (
            ('dense_sdpa', dense_sdpa, 0, True),
            ('packed_w4_sdpa', partial(attend_packed_window, keys=keys, bias=bias,
             right_padding=padding, scale=1.0), 1, True),
            ('natten_w4', partial(natten_window, natten, window_items=window_items), 1, True),
            ('masked_union_sdpa', partial(reference, mask=union_mask), 2, True),
            ('natten_union', partial(natten_union, natten, window_items=window_items), 2, False),
        )
        # The packed implementation returns the two special queries as well.
        for name, call, reference_id, trainable in variants:
            if name == 'packed_w4_sdpa':
                packed = call
                call = lambda *tensors: packed(*tensors)[:, SPECIALS:]
            expected, gradients = references[reference_id]
            try:
                result = profile(call, inputs, upstream, expected, warmup, iterations,
                                 gradients if trainable else None)
            except (RuntimeError, ValueError, NotImplementedError) as error:
                result = {'error': str(error), 'error_type': type(error).__name__}
            results[name] = result
            metrics[f'batch{size}_{name}_forward_ok'] = 'forward_ms' in result
            for key in ('forward_ms', 'forward_backward_ms'):
                if key in result:
                    metrics[f'batch{size}_{name}_{key}'] = result[key]
            _write(output / 'natten-benchmark.json', report)
            _event('yambda_natten_benchmark', batch=size, backend=name, **result)
    if not any(key.endswith('_forward_ms') for key in metrics):
        raise RuntimeError('No attention variant produced a valid measurement')
    return metrics


def run(config, output):
    wheel = Path(config['wheel']['path'])
    if not wheel.is_file() or file_sha256(wheel) != config['wheel']['sha256']:
        raise ValueError('NATTEN wheel is missing or differs from the pinned build')
    if torch.__version__ != '2.11.0+cu130' or torch.cuda.get_device_capability() != (7, 5):
        raise RuntimeError('Pilot requires the pinned PyTorch build on Turing')
    scratch = Path('/kaggle/temp')
    scratch.mkdir(parents=True, exist_ok=True)
    target = str(scratch / 'rhpr-natten-site')
    # Kaggle strips "+" from uploaded names. Pip needs the wheel's original tag.
    tagged_wheel = scratch / config['wheel']['filename']
    if not tagged_wheel.exists():
        tagged_wheel.symlink_to(wheel)
    subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-index', '--no-deps',
                    '--target', target, str(tagged_wheel)], check=True)
    sys.path.insert(0, target)
    import natten

    _event('yambda_natten_start', torch=torch.__version__, natten=natten.__version__)
    return benchmark(natten, config['pilot'], output, config['seed'])
