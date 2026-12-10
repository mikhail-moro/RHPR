"""Extend the existing Yambda and KuaiRecV2 cases without changing targets."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from prepare_kuairecv2_window512 import cases as kuai_cases, catalogue, eligible_events
from rhpr.gr.yambda_long_history import build_long_cases


def verify_tail(extended, baseline, levels):
    for split in ('train', 'validation', 'test'):
        width = 512 // levels - (7 if split == 'train' else 0)
        for key in ('contexts', 'users', 'targets'):
            name = f'{split}_{key}'
            values = extended[name][:, -width:] if key == 'contexts' else extended[name]
            np.testing.assert_array_equal(values, baseline[name], err_msg=name)


def yambda(source, baseline):
    output = build_long_cases(source, baseline,
                              'c07db8326739b23fd4fb0a25037304e78b2e916320ccf1b01dc904d2b1b376c7')
    root = baseline / 'prepared-cases'
    with np.load(root / 'anchors.npz', allow_pickle=False) as anchors:
        cohort = anchors['user_ids'][anchors['test_history_lengths'] >= 513]
    references = {}
    for split in ('train', 'validation', 'test'):
        with np.load(root / f'{split}-cases.npz', allow_pickle=False) as reference:
            baseline_select = np.isin(reference['user_ids'], cohort)
            for key, source_key in (('contexts', 'contexts'), ('users', 'user_ids'), ('targets', 'targets')):
                references[f'{split}_{key}'] = reference[source_key][baseline_select]
    verify_tail(output, references, 4)
    return output


def kuai(source, baseline):
    events_type = [('u', '<i4'), ('i', '<i4'), ('t', '<i8')]
    items_type = [('i', '<i4'), ('sid', '<i2', (8,))]
    items, sids, _ = catalogue([np.fromfile(source / f'day{day}.sids', dtype=items_type)
                               for day in range(1, 9)])
    events = np.concatenate([np.fromfile(source / f'day{day}.events', dtype=events_type)
                             for day in (7, 8)])
    output, missing, _ = kuai_cases(eligible_events(events), items, history_items=256)
    if missing:
        raise ValueError(f'Unexpected missing KuaiRecV2 SID events ({missing})')
    with np.load(baseline, allow_pickle=False) as frozen:
        np.testing.assert_array_equal(sids, frozen['sids'])
        verify_tail(output, frozen, 8)
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', choices=('yambda', 'kuai'))
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    arrays = {'yambda': yambda, 'kuai': kuai}[args.dataset](args.source, args.baseline)
    np.savez_compressed(args.output, **arrays)
    with args.output.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    print(json.dumps(dict(sha256=digest, users=len(arrays['test_users']),
                          train_rows=len(arrays['train_users']),
                          full_2048_train_rows=int(np.sum(arrays['train_contexts'][:, 0] >= 0)))))
