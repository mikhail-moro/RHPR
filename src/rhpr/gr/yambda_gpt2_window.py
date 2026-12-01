"""GPT-2 history prefill with windowed attention and dense SID readout."""
from functools import partial

import numpy as np
import torch
from torch.nn import functional as F

from rhpr.gr.ml1m_full_decoder import build_full_decoder, embed_prefix, generate_next
from rhpr.gr.ml1m_window_tiger import SID_LEVELS

DENSE_TRIAL = 'gpt2_dense_101'
SID_TRIAL = 'gpt2_sid_w8_global_101'
TRIALS = {DENSE_TRIAL: None, 'gpt2_w32_101': 32}
MATCHED_ROUTES = {
    DENSE_TRIAL: 'dense',
    'gpt2_sid_w8_global_101': 'sid_global',
    'gpt2_sid_w8_101': 'sid',
    'gpt2_w32_101': 'token',
}
WINDOW_TOKENS = 8 * SID_LEVELS


class CutlassHistory(torch.autograd.Function):
    """Call the ATen CUTLASS operators also used by xFormers' window path."""

    @staticmethod
    def forward(ctx, query, key, value, window_size, dropout, scale):
        # Mask type 1 is causal from the top left. All three tapes have the same length.
        result = torch.ops.aten._efficient_attention_forward(
            query, key, value, None, None, None, None, None, dropout, 1, True,
            scale=scale, window_size=window_size,
        )
        output, lse, seed, offset, max_q, max_k = result
        ctx.save_for_backward(query, key, value, output, lse, seed, offset)
        ctx.options = max_q, max_k, window_size, dropout, scale
        return output

    @staticmethod
    def backward(ctx, grad):
        query, key, value, output, lse, seed, offset = ctx.saved_tensors
        max_q, max_k, window_size, dropout, scale = ctx.options
        dq, dk, dv, _ = torch.ops.aten._efficient_attention_backward(
            grad.contiguous(), query, key, value, None, output, None, None, max_q, max_k,
            lse, dropout, seed, offset, 1, False, scale=scale, window_size=window_size,
        )
        return dq, dk, dv, None, None, None


def reference_attention(query, key, value, window_size, dropout, scale):
    mask = None
    if window_size is not None:
        positions = torch.arange(query.shape[1], device=query.device)
        lag = positions[:, None] - positions
        mask = (lag >= 0) & (lag < window_size)
    return F.scaled_dot_product_attention(
        query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2),
        attn_mask=mask, is_causal=mask is None, dropout_p=dropout, scale=scale,
    ).transpose(1, 2)


def build_gpt2(sids, config, seed, source, *, matched_attention=False):
    from transformers import GPT2Config, GPT2Model
    from transformers.pytorch_utils import Conv1D

    model = build_full_decoder(sids, config, seed, source)
    width = config['d_model']
    spec = GPT2Config(vocab_size=config['codebook_size'], n_embd=width, n_head=4,
                      n_layer=config['decoder_layers'], n_inner=config['d_ff'], n_positions=544,
                      bos_token_id=None, eos_token_id=None,
                      embd_pdrop=config['dropout'], resid_pdrop=config['dropout'],
                      attn_pdrop=config['dropout'], attn_implementation='sdpa')
    torch.manual_seed(seed)
    transformer = GPT2Model(spec)
    if matched_attention:
        spec.n_head = config['num_heads']
        head_dim = config['d_kv']
        inner = spec.n_head * head_dim
        for block in transformer.h:
            attn = block.attn
            attn.num_heads = spec.n_head
            attn.head_dim = head_dim
            attn.split_size = inner
            attn.scaling = head_dim**-.5
            attn.c_attn = Conv1D(3 * inner, width)
            attn.c_proj = Conv1D(width, inner)
            torch.nn.init.normal_(attn.c_attn.weight, std=spec.initializer_range)
            torch.nn.init.normal_(attn.c_proj.weight, std=spec.initializer_range / (2 * spec.n_layer)**.5)
    # GRID owns the SID, USER and BOS embeddings and the four vocabulary heads.
    del transformer.wte
    model.decoder.decoder = transformer
    return model


def sdpa_history_mask(observed, mode):
    observed = observed.bool()
    positions = torch.arange(observed.shape[1], device=observed.device)
    lag = positions[:, None] - positions
    if mode == 'dense':
        visible = lag >= 0
    elif mode == 'token':
        visible = (lag >= 0) & (lag < WINDOW_TOKENS)
    elif mode in ('sid', 'sid_global'):
        start = (~observed).sum(dim=1, keepdim=True)
        sid_position = positions - start - 2
        items = sid_position // SID_LEVELS
        item_lag = items[:, :, None] - items[:, None, :]
        special = (sid_position == -2) | (sid_position == -1)
        # With local USER/BOS, preserve the token-window rule for those keys.
        local = torch.where(special[:, None, :], lag < WINDOW_TOKENS, item_lag < 8)
        if mode == 'sid_global':
            local = local | special[:, None, :]
        visible = (lag >= 0) & local
    else:
        raise ValueError(f'Unsupported GPT-2 history mask: {mode}')
    # Give padded queries a diagonal key so every SDPA row is well defined.
    return ((visible & observed[:, None, :]) | (~observed[:, :, None] & (lag == 0))).unsqueeze(1)


def history_cache(model, tape, observed, *, window_size, sid_window=False, sdpa_mode=None):
    from transformers.cache_utils import DynamicCache

    stack = model.decoder.decoder
    cache = DynamicCache(config=stack.config)
    positions = torch.arange(tape.shape[1], device=tape.device)
    states = stack.drop(tape + stack.wpe(positions))
    unpack = None
    mask = None
    if sdpa_mode is not None:
        mask = sdpa_history_mask(observed, sdpa_mode)
    elif sid_window:
        from rhpr.gr.yambda_prefill_finetune import prefill_mask

        mask = prefill_mask(observed, len(positions), window_items=window_size // SID_LEVELS,
                            same_level=False, dense_boundary=False)
        mask = mask | (~observed.bool()[:, None, :, None] & (positions[:, None] == positions))
    else:
        padding = (~observed.bool()).sum(1, keepdim=True)
        length = tape.shape[1]
        packed = (positions + padding) % length
        unpack = (positions - padding) % length
        # Valid queries cannot see right padding in causal attention.
        states = states.gather(1, packed[..., None].expand_as(states))
    attend = CutlassHistory.apply if tape.is_cuda else reference_attention
    for layer_index, block in enumerate(stack.h):
        layer = block.attn
        qkv = layer.c_attn(block.ln_1(states))
        shape = (*qkv.shape[:2], 3, layer.num_heads, layer.head_dim)
        query, key, value = qkv.reshape(shape).unbind(dim=2)
        dropout = layer.attn_dropout.p if model.training else 0.0
        if mask is None:
            indices = unpack[..., None, None].expand_as(key)
            cache.update(key.gather(1, indices).transpose(1, 2),
                         value.gather(1, indices).transpose(1, 2), layer_index)
            output = attend(query, key, value, window_size, dropout, layer.scaling)
        else:
            query, key, value = (part.transpose(1, 2) for part in (query, key, value))
            cache.update(key, value, layer_index)
            output = F.scaled_dot_product_attention(query, key, value, attn_mask=mask,
                                                    dropout_p=dropout, scale=layer.scaling).transpose(1, 2)
        states = states + layer.resid_dropout(layer.c_proj(output.flatten(2)))
        states = states + block.mlp(block.ln_2(states))
    return cache


def grouped_readout(model, inputs, mask, cache, history_positions, query_positions):
    stack = model.decoder.decoder
    states = stack.drop(inputs + stack.wpe(query_positions))
    for block in stack.h:
        states = block(states, attention_mask=mask, past_key_values=cache, use_cache=True)
    return stack.ln_f(states).reshape(inputs.shape[0], -1, SID_LEVELS, inputs.shape[-1])


def history_prefill(model, tape, observed, *, window_size, sid_window=False, sdpa_mode=None):
    cache = history_cache(model, tape[:, :-1], observed[:, :-1], window_size=window_size,
                          sid_window=sid_window, sdpa_mode=sdpa_mode)
    return model.decoder(sequence_embedding=tape[:, -1:], attention_mask=observed, encoder_output=None,
                         encoder_attention_mask=None, use_cache=True, past_key_values=cache)


def verify_cuda_kernel(window_size):
    shape = (2, 129, 4, 32)
    inputs = tuple((torch.randn(shape, device='cuda', dtype=torch.float16) * .5).requires_grad_()
                   for _ in range(3))
    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
        expected = reference_attention(*inputs, window_size, 0.0, 32**-.5)
    actual = CutlassHistory.apply(*inputs, window_size, 0.0, 32**-.5)
    torch.testing.assert_close(actual, expected, atol=.002, rtol=.02)
    gradient = torch.randn_like(actual)
    for received, reference in zip(torch.autograd.grad(actual, inputs, gradient),
                                   torch.autograd.grad(expected, inputs, gradient), strict=True):
        torch.testing.assert_close(received, reference, atol=.003, rtol=.03)


def benchmark(model, cases, sids, window_size, loss_fn, *, sid_window=False, sdpa_mode=None):
    from rhpr.gr.experiment import _autocast, _model_batch
    from rhpr.gr.yambda_flex_pilot import measure

    train, validation = (cases[part] for part in ('train', 'validation'))
    rng = np.random.default_rng(101)
    val_rows = rng.choice(len(validation[1]), 16, replace=False)
    train_rows = rng.choice(len(train[1]), 16, replace=False)
    val = _model_batch(*(part[val_rows] for part in validation), sids, 'cuda:0')
    batch = _model_batch(*(part[train_rows] for part in train), sids, 'cuda:0')
    history_options = dict(window_size=window_size, sid_window=sid_window, sdpa_mode=sdpa_mode)
    prefill = partial(history_cache, model, **history_options)

    def backward():
        model.zero_grad(set_to_none=True)
        with _autocast('fp16', 'cuda:0'):
            loss = loss_fn(model, batch)
        (1024 * loss).backward()
        return loss

    with torch.random.fork_rng(devices=[0]):
        cutlass = not sid_window and sdpa_mode is None
        if cutlass:
            verify_cuda_kernel(window_size)
        model.eval()
        with torch.inference_mode():
            _, scores = generate_next(model, val['attention_mask_encoder'][:2], val['input_ids'][:2],
                                      val['user_id'][:2],
                                      history_prefill=partial(history_prefill, **history_options))
            if not torch.isfinite(scores).all():
                raise FloatingPointError('Nonfinite GPT-2 pilot beam scores in FP32')
        with torch.inference_mode(), _autocast('fp16', 'cuda:0'):
            tape, observed = embed_prefix(model, val['input_ids'], val['attention_mask_encoder'], val['user_id'])
            prefill_ms = measure(lambda: prefill(tape[:, :-1], observed[:, :-1]), 5, 20)
        model.train()
        train_ms = measure(backward, 4, 12)
        loss = backward()
        if not torch.isfinite(loss) or not all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None):
            raise FloatingPointError('Nonfinite GPT-2 pilot loss or gradients')
        model.zero_grad(set_to_none=True)
    report = dict(prefill_fp16_ms=prefill_ms, train_microbatch_forward_backward_fp16_ms=train_ms,
                  batch_rows=16, prefill_positions=tape.shape[1]-1, window_tokens=window_size,
                  cuda_kernel='aten._efficient_attention (CUTLASS)' if cutlass else 'masked_sdpa')
    if cutlass:
        report['parity_forward_backward_fp16'] = True
    return report
