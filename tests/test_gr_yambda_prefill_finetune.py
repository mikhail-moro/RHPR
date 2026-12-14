from importlib.util import find_spec
from copy import deepcopy
from functools import partial
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))


@unittest.skipUnless(find_spec('torch') and find_spec('transformers'), 'PyTorch and Transformers required')
class YambdaPrefillTest(unittest.TestCase):
    def test_readout_groups_match_independent_causal_forward_passes(self):
        import torch
        from torch import nn
        from transformers import T5Config, __version__
        from transformers.models.t5.modeling_t5 import T5Stack

        if __version__ != '5.22.1':
            self.skipTest('Requires pinned Transformers')
        from rhpr.gr.yambda_aggregate_heads import aggregate_cache, aggregate_prefill, enable_summary_mlp
        from rhpr.gr.yambda_dual_attention import (LEVEL_HEAD_ROUTES, STAGE_ROUTES,
                                                  serialise_attention, stage_attention_mask)
        from rhpr.gr.yambda_qformer import TRIALS as LOCAL_TRIALS, configure, item_target_states
        from rhpr.gr.yambda_prefill_finetune import PREFILL_ROUTES, prefill_mask, target_states, target_tape

        config = T5Config(d_model=8, d_kv=4, d_ff=16, num_heads=6, num_layers=4, dropout_rate=0.0,
                          is_decoder=True, is_encoder_decoder=False, attn_implementation='sdpa')

        class Decoder(nn.Module):
            def __init__(self, config=config):
                super().__init__()
                self.decoder = T5Stack(config)
                self.bos_token = nn.Parameter(torch.zeros(1, 8))

            def forward(self, sequence_embedding, attention_mask, use_cache, past_key_values, **kwargs):
                result = self.decoder(inputs_embeds=sequence_embedding, attention_mask=attention_mask,
                                      use_cache=use_cache, past_key_values=past_key_values)
                return result.last_hidden_state, result.past_key_values

        embeddings = nn.Embedding(36, 8)
        def offsets(codes, width, levels, observed):
            return (codes + torch.arange(codes.shape[-1]) % levels * width).masked_fill(~observed.bool(), 0)

        model = SimpleNamespace(decoder=Decoder().eval(), _add_repeating_offset_to_rows=offsets,
                                get_embedding_table=lambda _: embeddings, num_embeddings_per_hierarchy=9, num_hierarchies=4,
                                user_embedding=nn.Embedding(6, 8), training=False)
        ids = torch.arange(40).view(1, -1).repeat(2, 1) % 9
        ids[1, :4] = -1
        targets = torch.tensor([[[0, 1, 2, 3], [4, 5, 6, 7]], [[0, 1, 5, 2], [5, 6, 7, 0]]])
        batch = dict(input_ids=ids, attention_mask_encoder=ids.ge(0).long(), future_ids=targets,
                     user_id=torch.tensor([[0], [1]]))

        def check_route(route):
            tape, observed = target_tape(model, batch)
            trained = target_states(model, batch, **route)
            for offset, end in enumerate((tape.shape[1] - 4, tape.shape[1])):
                available = observed[:, :end]
                if 'history_mask' in route:
                    mask = route['history_mask'](available, end, dense_boundary=False)
                else:
                    mask = prefill_mask(available, end, **route, dense_boundary=False)
                positions = torch.arange(end)
                mask[:, :, -4:] = available[:, None, None, :].bool() & (positions[-4:, None] >= positions)
                expected, _ = model.decoder(tape[:, :end], mask, False, None)
                torch.testing.assert_close(trained[:, offset], expected[:, -4:])

        def check_summary_readout():
            tape, observed = target_tape(model, batch)
            trained = target_states(model, batch, window_items=None, same_level=False, history_cache=aggregate_cache)
            for offset, boundary in enumerate((tape.shape[1] - 7, tape.shape[1] - 3)):
                first, cache = aggregate_prefill(model, tape[:, :boundary], observed[:, :boundary])
                torch.testing.assert_close(first[:, 0], trained[:, offset, 0])
                for level in range(1, 4):
                    end = boundary + level
                    output, cache = model.decoder(tape[:, end - 1:end], observed[:, :end], True, cache)
                    torch.testing.assert_close(output[:, 0], trained[:, offset, level])
            return trained

        with torch.inference_mode():
            for window, same_level in PREFILL_ROUTES.values():
                with self.subTest(window=window, same_level=same_level):
                    check_route(dict(window_items=window, same_level=same_level))
            route = dict(window_items=1, same_level=True, split_heads=True)
            mask = prefill_mask(torch.ones((1, 14), dtype=torch.bool), 14, **route)
            self.assertEqual(torch.where(mask[0, 0, 8])[0].tolist(), [0, 1, 6, 7, 8])
            self.assertEqual(torch.where(mask[0, 3, 8])[0].tolist(), [0, 1, 4, 8])
            check_route(route)
            for name, heads in LEVEL_HEAD_ROUTES.items():
                with self.subTest(name=name):
                    fixed = dict(window_items=None, same_level=False, head_levels=heads)
                    observed = torch.ones((1, 14), dtype=torch.bool)
                    fixed_mask = prefill_mask(observed, 14, **fixed)
                    keys = list(range(9)) if heads[0] < 0 else [0, 1, 2, 6]
                    self.assertEqual(torch.where(fixed_mask[0, 0, 8])[0].tolist(), keys)
                    torch.testing.assert_close(fixed_mask[0, :, -1], observed.expand(6, -1))
                    self.assertFalse(fixed_mask.triu(1).any())
                    check_route(fixed)
            avg = check_summary_readout()
        enable_summary_mlp(model, residual=True)
        with torch.inference_mode():
            torch.testing.assert_close(avg, check_summary_readout())
        enable_summary_mlp(model, residual=False)
        with torch.inference_mode():
            self.assertFalse(torch.equal(avg, check_summary_readout()))
        base = model.decoder
        observed = torch.ones((1, 26), dtype=torch.bool)
        local_keys = [0, 1, *range(10, 23)]
        level_keys = [0, 1, 2, 6, 10, 14, 18, 22]
        for name, (stages, parallel) in STAGE_ROUTES.items():
            with self.subTest(name=name):
                model.decoder = deepcopy(base)
                serialise_attention(model, parallel=parallel)
                model.decoder.eval()
                mask_fn = partial(stage_attention_mask, stages=stages)
                mask = mask_fn(observed, 26, dense_boundary=False)
                keys = {'swa': local_keys, 'lia': level_keys, 'sa': list(range(23))}
                self.assertEqual(torch.where(mask[0, 0, 22])[0].tolist(), keys[stages[0]])
                self.assertEqual(torch.where(mask[0, -1, 22])[0].tolist(), keys[stages[1]])
                with torch.inference_mode():
                    check_route(dict(window_items=None, same_level=False, history_mask=mask_fn))
        wide = deepcopy(config)
        wide.num_heads = 12
        model.decoder = Decoder(wide).eval()
        serialise_attention(model, stages=3)
        mask_fn = partial(stage_attention_mask, stages=('swa', 'lia', 'swa'),
                          window_items=8, heads_per_stage=4)
        full = torch.ones((1, 42), dtype=torch.bool)
        mask = mask_fn(full, 42, dense_boundary=False)
        self.assertEqual(mask.shape, (1, 12, 42, 42))
        self.assertEqual(torch.where(mask[0, 0, 38])[0].tolist(), [0, 1, *range(10, 39)])
        self.assertEqual(torch.where(mask[0, 4, 38])[0].tolist(), [0, 1, *range(2, 39, 4)])
        torch.testing.assert_close(mask[:, :4], mask[:, 8:])
        with torch.inference_mode():
            check_route(dict(window_items=None, same_level=False, history_mask=mask_fn))
            tape, seen = target_tape(model, batch)
            end = tape.shape[1] - 4
            history = mask_fn(seen[:, :end], end, dense_boundary=False)
            _, cache = model.decoder(tape[:, :end], history, True, None)
            self.assertEqual(len(cache.layers), 12)
            expected, cache = model.decoder(tape[:, end:end + 1], seen[:, :end + 1], True, cache)
            self.assertTrue(all(cache.get_seq_length(i) == end + 1 for i in range(12)))
            hidden = target_states(model, batch, window_items=None, same_level=False, history_mask=mask_fn)
            torch.testing.assert_close(hidden[:, -1, 0], expected[:, 0])
        for name in LOCAL_TRIALS:
            with self.subTest(item_boundary=name):
                model.decoder = deepcopy(base)
                _, cache_history = configure(model, name, 101)
                with torch.inference_mode():
                    tape, seen = target_tape(model, batch)
                    grouped = item_target_states(model, batch, cache_history=cache_history)
                    for target, end in enumerate((tape.shape[1] - 7, tape.shape[1] - 3)):
                        cache = cache_history(model, tape[:, :end], seen[:, :end])
                        inputs = [model.decoder.bos_token.expand(tape.shape[0], 1, -1),
                                  *tape[:, end:end + 3].split(1, dim=1)]
                        for level, current in enumerate(inputs):
                            observed_prefix = torch.nn.functional.pad(seen[:, :end], (0, level + 1), value=1)
                            expected, cache = model.decoder(current, observed_prefix, True, cache)
                            torch.testing.assert_close(grouped[:, target, level], expected[:, 0])
                    changed = targets.clone()
                    changed[:, 0, -1] = (changed[:, 0, -1] + 1) % 9
                    recoded = item_target_states(model, {**batch, 'future_ids': changed}, cache_history=cache_history)
                    torch.testing.assert_close(grouped[:, 0], recoded[:, 0])
        model.decoder = base
        serialise_attention(model)
        model.decoder.eval()
        with torch.inference_mode():
            check_route(route)
