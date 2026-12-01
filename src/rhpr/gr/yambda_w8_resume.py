"""Locate and verify already-published output from the timed-out W8 notebook."""
import os
from pathlib import Path

from rhpr.gr.data import file_sha256
from rhpr.gr.yambda_dual_attention import W8_RESUME_TRIALS


def locate_checkpoints(source, input_root=None):
    if input_root is None:
        input_root = Path(os.environ.get('RHPR_INPUT_ROOT', '/kaggle/input'))
    owner, slug = source['kernel'].split('/')
    paths = [input_root / 'notebooks' / owner / slug, input_root / 'kernels' / owner / slug,
             input_root / owner / slug, input_root / slug]
    paths.extend(sorted({p.parents[2] for p in input_root.rglob('generator-last.pt')
                         if slug in p.parts and p.parent.name == W8_RESUME_TRIALS[0] and p.parents[1].name == 'trials'}))
    for root in paths:
        if not all((root / name).is_file() for name in source['files']):
            continue
        for name, spec in source['files'].items():
            path = root / name
            if (path.stat().st_size, file_sha256(path)) != (spec['size_bytes'], spec['sha256']):
                raise ValueError(f'W8 continuation artifact changed: {name}')
        return {trial: str(root / 'trials' / trial) for trial in W8_RESUME_TRIALS}
    raise FileNotFoundError(f'Outputs of {source["kernel"]} were not mounted by Kaggle')
