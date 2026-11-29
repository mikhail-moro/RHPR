from importlib.util import find_spec
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))


@unittest.skipUnless(find_spec('torch') and find_spec('transformers'), 'PyTorch and Transformers required')
class FactorizedCausalityTest(unittest.TestCase):
    def test_grouped_logits_match_individual_prefixes_and_exclude_unseen_suffix(self):
        import torch
        from torch import nn
        from transformers import T5Config, __version__
        from transformers.models.t5.modeling_t5 import T5Stack

        if __version__ != '5.22.1':
            self.skipTest('Requires the experiment’s pinned T5 stack')
        from rhpr.gr.yambda_factorized_decoder import MODES, teacher_forced_logits

        def stack(layers):
            config = T5Config(d_model=8, d_kv=4, d_ff=16, num_heads=2, num_layers=layers,
                              is_decoder=True, is_encoder_decoder=False, dropout_rate=0,
                              attn_implementation='sdpa')
            network = T5Stack(config).eval()
            for block in network.block:
                del block.layer[1]
            return network

        embeddings = nn.Embedding(36, 8)
        model = SimpleNamespace(
            decoder=SimpleNamespace(decoder=stack(3), decoder_mlp=nn.ModuleList(nn.Linear(8, 9) for _ in range(4)),
                                    bos_token=torch.zeros(1, 8)),
            local_sid_stack=stack(1), get_embedding_table=lambda _: embeddings,
            num_embeddings_per_hierarchy=9, user_embedding=nn.Embedding(5, 8))
        history = torch.tensor([[-1, -1, -1, -1, 0, 1, 2, 3], [-1] * 8])
        targets = torch.tensor([[[4, 5, 6, 7], [0, 7, 8, 1]], [[1, 2, 3, 4], [5, 6, 7, 8]]])
        grouped = dict(input_ids=history, attention_mask_encoder=history.ge(0),
                       user_id=torch.tensor([[3], [1]]), future_ids=targets)
        with torch.inference_mode():
            for mode in MODES:
                with self.subTest(mode=mode):
                    model.factorized_pooling = mode
                    logits = teacher_forced_logits(model, grouped)
                    for idx in range(targets.shape[1]):
                        prefix = torch.cat((history, targets[:, :idx].flatten(1)), dim=1)
                        one = {**grouped, 'input_ids': prefix, 'attention_mask_encoder': prefix.ge(0),
                               'future_ids': targets[:, idx:idx + 1]}
                        for parallel, individual in zip(logits, teacher_forced_logits(model, one), strict=True):
                            torch.testing.assert_close(parallel[:, idx], individual[:, 0])
                    changed = targets.clone()
                    changed[:, 0, 2:] = (changed[:, 0, 2:] + 1) % 9
                    for level, (original, edited) in enumerate(zip(
                            logits, teacher_forced_logits(model, {**grouped, 'future_ids': changed}), strict=True)):
                        if level < 3:
                            torch.testing.assert_close(original[:, 0], edited[:, 0])
