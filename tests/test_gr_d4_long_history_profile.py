"""Long-history profiling records the largest batch that fits each route."""
import json
import tempfile
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import torch

from rhpr.gr import d4_window512


class LongHistoryProfileTest(TestCase):
    def test_oom_falls_back_and_records_each_route(self):
        class Model:
            def cuda(self):
                return self

        def batches(sids, rows, length, device):
            return rows, None

        def benchmark(model, batch, window, tiled, settings):
            if batch == 16:
                raise torch.cuda.OutOfMemoryError('test')
            return dict(optimizer_step_ms=10.0, training_peak_bytes=123, timed_amp_skips=0)

        config = dict(seed=101, generator={}, profile=dict(history_lengths=[1024],
                      physical_batch_sizes=[16, 8], warmup=1, iterations=2))
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            with patch.object(d4_window512, 'synthetic_catalogue', return_value=object()), \
                 patch.object(d4_window512, 'build_full_decoder', return_value=Model()), \
                 patch.object(d4_window512, 'synthetic_batches', side_effect=batches), \
                 patch.object(d4_window512, 'optimizer_benchmark', side_effect=benchmark), \
                 patch.object(torch.cuda, 'get_device_name', return_value='test'), \
                 patch.object(torch.cuda, 'empty_cache'):
                d4_window512.profile_long_histories(config, 'source', output)
            report = json.loads((output / 'long-history-profile.json').read_text())
            self.assertEqual(len(report['cases']), 4)
            for result in report['cases'].values():
                self.assertEqual(result['physical_batch_size'], 8)
                self.assertEqual(result['attempted_batch_sizes'], [16])
