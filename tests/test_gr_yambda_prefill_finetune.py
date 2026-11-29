from importlib.util import find_spec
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
        from rhpr.gr.yambda_prefill_finetune import PREFILL_ROUTES, prefill_mask, target_states, target_tape

        config = T5Config(d_model=8, d_kv=4, d_ff=16, num_heads=2, num_layers=2, dropout_rate=0.0,
                          is_decoder=True, is_encoder_decoder=False, attn_implementation='sdpa')

        class Decoder(nn.Module):
            def __init__(self):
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
                                get_embedding_table=lambda _: embeddings, num_embeddings_per_hierarchy=9,
                                user_embedding=nn.Embedding(6, 8))
        ids = torch.arange(40).view(1, -1).repeat(2, 1) % 9
        ids[1, :4] = -1
        targets = torch.tensor([[[0, 1, 2, 3], [4, 5, 6, 7]], [[0, 1, 5, 2], [5, 6, 7, 0]]])
        batch = dict(input_ids=ids, attention_mask_encoder=ids.ge(0).long(), future_ids=targets,
                     user_id=torch.tensor([[0], [1]]))
        with torch.inference_mode():
            tape, observed = target_tape(model, batch)
            for window, same_level in PREFILL_ROUTES.values():
                with self.subTest(window=window, same_level=same_level):
                    route = dict(window_items=window, same_level=same_level)
                    trained = target_states(model, batch, **route)
                    for offset, end in enumerate((tape.shape[1] - 4, tape.shape[1])):
                        available = observed[:, :end]
                        mask = prefill_mask(available, end, **route, dense_boundary=False)
                        positions = torch.arange(end)
                        mask[:, :, -4:] = available[:, None, None, :].bool() & (positions[-4:, None] >= positions)
                        expected, _ = model.decoder(tape[:, :end], mask, False, None)
                        torch.testing.assert_close(trained[:, offset], expected[:, -4:])
