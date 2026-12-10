"""Extend the pinned Yambda cases using the original sequence file."""
import numpy as np

from rhpr.gr.data import file_sha256
from rhpr.gr.yambda_window_tiger import build_cases


def build_long_cases(source, baseline, source_sha256):
    import pyarrow.parquet as pq

    if file_sha256(source) != source_sha256:
        raise ValueError('Yambda listens differ from the original split')
    root = baseline / 'prepared-cases'
    with np.load(root / 'anchors.npz', allow_pickle=False) as anchors:
        cohort = anchors['user_ids'][anchors['test_history_lengths'] >= 513]
    source_ids = np.load(root / 'source-item-ids.npy', allow_pickle=False)
    if len(source_ids) != 819432 or np.any(source_ids[1:] <= source_ids[:-1]):
        raise ValueError('Unexpected frozen Yambda catalogue order')
    table = pq.read_table(source, columns=['uid', 'item_id', 'timestamp'])
    users, items, times = (table[name].combine_chunks() for name in table.column_names)
    offsets = items.offsets.to_numpy()
    np.testing.assert_array_equal(offsets, times.offsets.to_numpy())
    splits, _, _ = build_cases(np.arange(len(users), dtype=np.int64), offsets,
                               items.values.to_numpy(), times.values.to_numpy(), source_ids, 512)
    return {f'{split}_{key}': array[np.isin(arrays[1], cohort)]
            for split, arrays in splits.items()
            for key, array in zip(('contexts', 'users', 'targets'), arrays, strict=True)}
