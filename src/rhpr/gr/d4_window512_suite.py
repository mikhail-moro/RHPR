"""Two matched seeds for SA and token SWA on the fixed long-history cohorts."""
import argparse
from copy import deepcopy
from functools import partial
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
import traceback
from types import SimpleNamespace

import numpy as np
import torch

from rhpr.gr.d4_window512 import configure_prediction, enable_history_conv, eval_prefill, train_loss, with_peak_memory
from rhpr.gr.data import file_sha256
from rhpr.gr.experiment import _evaluate, _event, _model_batch, _train_generator, _write
from rhpr.gr.ml1m_full_decoder import build_full_decoder, embed_prefix
from rhpr.gr.study_parallel import atomic_json

SPLIT_NAMES = ('train', 'validation', 'test')


def example_arrays(original, name):
    return tuple(original[f'{name}_{key}'] for key in ('contexts', 'users', 'targets'))


def validate_split(cases, sids, users, blocks, levels):
    if sids.ndim != 2 or sids.shape[1] != levels or np.any(sids < 0):
        raise ValueError('Wrong SID index shape or negative codes')
    for split, (prefix, uid, targets) in cases.items():
        training = split == 'train'
        rows = users*blocks if training else users
        items = 512//levels - 7 if training else 512//levels
        if (prefix.shape != (rows, items) or uid.shape != (rows,)
                or targets.shape != ((rows, 8) if training else (rows,))):
            raise ValueError(f'Unexpected long-history {split} shape')
        if prefix.min() < 0 or prefix.max() >= len(sids) or targets.min() < 0 or targets.max() >= len(sids):
            raise ValueError(f'{split} points outside the full-history SID input')
    validation_users = cases['validation'][1]
    if (len(np.unique(validation_users)) != users
            or not np.array_equal(validation_users, cases['test'][1])
            or not np.array_equal(np.repeat(validation_users, blocks), cases['train'][1])):
        raise ValueError('Training and holdout users differ')


def dataset_input(name, plan):
    config = plan['config']
    if name == 'yambda':
        parent = Path(plan['yambda'])
        with np.load(parent/'prepared-cases/anchors.npz',allow_pickle=False) as anchors:
            keep = anchors['user_ids'][anchors['test_history_lengths'] >= 513]
        cases = {}
        for split in SPLIT_NAMES:
            with np.load(parent/'prepared-cases'/f'{split}-cases.npz',allow_pickle=False) as f:
                select = np.isin(f['user_ids'],keep)
                cases[split] = f['contexts'][select], f['user_ids'][select], f['targets'][select]
        sids=np.load(parent/'frozen-indexes/items-42.npy',allow_pickle=False)
        validate_split(cases,sids,7700,2,4)
        width = 256
    else:
        with np.load(plan['kuai'],allow_pickle=False) as f:
            sids = f['sids']
            cases = {split:example_arrays(f,split) for split in SPLIT_NAMES}
        validate_split(cases,sids,config['kuai']['users'],1,8)
        width = config['kuai']['codebook_size']
    if sweep := config.get('history_length_sweep'):
        root = Path(plan['long_histories'])
        if name == 'kuai' and 'yambda_listens' in sweep:
            from rhpr.offline_runtime import resolve_dataset_directory
            root = resolve_dataset_directory(sweep['path'])
        path = root / f'{name}-long.npz'
        with np.load(path, allow_pickle=False) as packed:
            extended = {split: example_arrays(packed, split) for split in SPLIT_NAMES}
        from rhpr.gr.movie_data import case_digest

        if {split: case_digest(arrays) for split, arrays in extended.items()} != sweep['case_sha256'][name]:
            raise ValueError(f'{name} extended histories differ from the pin')
        for split, (prefix, users, targets) in extended.items():
            old_prefix, old_users, old_targets = cases[split]
            expected_width = 2048 // sids.shape[1] - (7 if split == 'train' else 0)
            if (prefix.shape != (len(old_prefix), expected_width)
                    or not np.array_equal(prefix[:, -old_prefix.shape[1]:], old_prefix)
                    or not np.array_equal(users, old_users)
                    or not np.array_equal(targets, old_targets)):
                raise ValueError(f'{name} {split} differs from the original cohort or targets')
        cases = extended
    if sids.max() >= width:
        raise ValueError('SID code exceeds the full codebook')
    # The free beam only needs exact path-to-item lookup, so a trie is unnecessary.
    sid_to_item = {tuple(map(int,row)):i for i,row in enumerate(sids)}
    if len(sids)!=len(sid_to_item):
        raise ValueError('Catalogue contains a duplicate complete SID')
    index = SimpleNamespace(sids=sids,sid_to_item=sid_to_item,sid_length=sids.shape[1],num_items=len(sids))
    return cases,index,width


def validate_method_schedule(training, selection, curves, *, allow_time_budget=False):
    last = selection['training_epochs']
    expected = list(range(training['validation_interval'], last + 1, training['validation_interval']))
    reason = selection['stopping_reason']
    budget_exit = allow_time_budget and reason == 'time_budget'
    if (not 0 < last <= training['max_epochs']
            or not expected
            or (not budget_exit and (last < training['min_epochs'] or expected[-1] != last
                                     or reason not in ('epoch_limit', 'early_stopping')))
            or [row['epoch'] for row in curves if 'validation' in row] != expected):
        raise RuntimeError('The method grid did not follow its registered validation schedule')


def fit(trial, cases, index, width, plan, output):
    from rhpr.gr.sid_study import state_digest

    config = deepcopy(plan['config'])
    config['seed'] = trial['seed']
    long_history = config.get('history_length_sweep')
    extended_trial = long_history and 'history_tokens' in trial
    history_items = trial.get('history_tokens', 512) // index.sid_length
    if long_history:
        cases = {split: (prefix[:, -(history_items - (7 if split == 'train' else 0)):], users, targets)
                 for split, (prefix, users, targets) in cases.items()}
        config['training'].update(long_history['dataset_training'][trial['dataset']])
        if time_limits := long_history.get('trial_time_limits_seconds'):
            config['training']['max_seconds'] = time_limits[trial['id']]
    config['data'] = {'history_items': history_items}
    config['generator']['codebook_size'] = width
    config['attention_route'] = trial
    checkpoint = plan.get('checkpoints', {}).get(trial['id'])
    if checkpoint:
        config['training'].update(checkpoint.get('schedule', {}))
        if time_limits := config['continuation'].get('trial_time_limits_seconds'):
            config['training']['max_seconds'] = time_limits[trial['id']]
    model = build_full_decoder(index.sids, config['generator'], trial['seed'], plan['source'])
    initial = state_digest(model.state_dict())
    method = trial.get('method', 'token')
    if method == 'conv':
        with torch.random.fork_rng(devices=[]):
            enable_history_conv(model, trial['window'])
    model.cuda()
    configure_prediction(model, trial['window'], trial['tiled_eval'],
                         shared_beam_cache=True, method=method)
    model.eval()
    sample = _model_batch(*(array[:2] for array in cases['validation']), index.sids, 'cuda:0')
    with torch.inference_mode():
        inputs = dict(attention_mask=sample['attention_mask_encoder'], input_ids=sample['input_ids'],
                      user_id=sample['user_id'])
        legacy_ids, legacy_scores = model.generate(**inputs, shared_beam_cache=False)
        shared_ids, shared_scores = model.generate(**inputs)
        torch.testing.assert_close(shared_ids, legacy_ids, rtol=0, atol=0)
        torch.testing.assert_close(shared_scores, legacy_scores, rtol=1e-4, atol=0)
    _event('d4_shared_beam_cache_verified', trial=trial['id'], samples=len(sample['input_ids']))
    resume_from = Path(checkpoint['directory']) if checkpoint else None
    if checkpoint:
        source_curves = json.loads((resume_from/'training-curves.json').read_text())
        previous_validations = [row['epoch'] for row in source_curves if 'validation' in row]
        resumed_from_epoch = checkpoint['epoch']
        if extended_trial:
            source_selection = json.loads((resume_from/'training-selection.json').read_text())
            validate_method_schedule(config['training'], source_selection, source_curves, allow_time_budget=True)
        elif not previous_validations or previous_validations[-1] != resumed_from_epoch:
            raise ValueError('The source checkpoint must end at its registered validation epoch')
    selection = _train_generator(model,None,index,config,output,'cuda:0',
                                 example_builder=lambda _, unused, split: cases[split],
                                 resume_from=resume_from,
                                 loss_fn=partial(train_loss, window=trial['window'], tiled=trial['tiled_train'], method=method))
    curves = json.loads((output/'training-curves.json').read_text())
    training = config['training']
    if config.get('method_grid') or extended_trial:
        validate_method_schedule(training, selection, curves, allow_time_budget=bool(extended_trial or checkpoint))
        if checkpoint and selection['resumed_from_epoch'] != resumed_from_epoch:
            raise RuntimeError('The resumed epoch differs from the registered source')
    elif resume_from is None:
        if selection['training_epochs'] != 10 or selection['validation_checks'] != 1:
            raise RuntimeError('Expected exactly ten full epochs and one quality validation')
    else:
        last = selection['training_epochs']
        validation_epochs = [row['epoch'] for row in curves if 'validation' in row]
        interval = training['validation_interval']
        expected_validation = previous_validations + list(range(resumed_from_epoch + interval, last + 1, interval))
        budget_exit = long_history and selection['stopping_reason'] == 'time_budget'
        if (selection['resumed_from_epoch'] != resumed_from_epoch
                or not training['min_epochs'] <= last <= training['max_epochs']
                or validation_epochs != expected_validation
                or (not budget_exit and (selection['stopping_reason'] not in ('epoch_limit', 'early_stopping')
                                         or validation_epochs[-1] != last))):
            raise RuntimeError('The plateau continuation did not follow its registered epoch and validation schedule')
    if resume_from is not None or config.get('method_grid') or long_history:
        test, ids, scores = _evaluate(
            model, cases['test'], index, training['evaluation_batch_size'], 'cuda:0',
            precision=training['evaluation_precision'],
        )
        _write(output/'test-metrics.json', dict(epoch=selection['best_epoch'], **test))
        np.savez_compressed(output/'test-best-predictions.npz', semantic_ids=ids, scores=scores,
                            user_ids=cases['test'][1], target_item_ids=cases['test'][2])
        selection.update(test_ndcg10=test['ndcg@10'],test_recall10=test['recall@10'],
                         test_seconds=test['seconds'])
    return dict(seed=trial['seed'],dataset=trial['dataset'],window=trial['window'],
                history_tokens=history_items * index.sid_length,
                method=method,
                parameters=sum(parameter.numel() for parameter in model.parameters()),
                initialization_group=f"{trial['dataset']}_{trial['seed']}",initial_state_sha256=initial,
                train_targets=len(cases['train'][2])*8,val_users=len(cases['validation'][1]),
                warm_epoch_median_seconds=median(
                    r['train_seconds'] for r in curves[checkpoint['epoch'] if checkpoint else 1:]
                ),
                **selection)


def run_worker(plan, slot):
    import transformers
    from rhpr.gr.ml1m_devices import check_worker

    config = plan['config']
    execution = {**config['execution'], 'worker_devices': ['cuda:0']}
    if not execution.get('colab_gpu'):
        execution['kaggle_gpu'] = 'T4'
    check_worker({'execution': execution}, transformers.__version__)
    torch.set_num_threads(1)
    output=Path(plan['output'])
    status_path=output/'workers'/f'worker-{slot}.json'
    status=dict(results={},failures=[])
    cached=None
    for trial in plan['assignments'][slot]['trials']:
        name=trial['id']
        directory=output/'trials'/name
        directory.mkdir(parents=True,exist_ok=True)
        _event('d4_window512_quality_trial_start',trial=name,**{k:v for k,v in trial.items() if k!='id'})
        try:
            if trial['dataset']!=cached:
                cases,index,width=dataset_input(trial['dataset'],plan)
                if config.get('item_window_sweep') and not config.get('continuation'):
                    from rhpr.gr.d4_window512 import synthetic_batches, verify_backward

                    sample = index.sids[:4096]
                    probe = build_full_decoder(
                        sample, {**config['generator'], 'codebook_size': width}, trial['seed'], plan['source']
                    ).cuda()
                    batch, _ = synthetic_batches(sample, 2, 512, 'cuda:0')
                    windows = sorted({entry['window'] for entry in config['trials']})
                    checks = verify_backward(probe, batch, precision='fp16', threshold=0.04, windows=windows)
                    _event('d4_window512_sweep_backward_passed', dataset=trial['dataset'], parity=checks)
                    del probe, batch
                cached=trial['dataset']
            status['results'][name]=fit(trial,cases,index,width,plan,directory)
            _event('d4_window512_quality_trial_complete',trial=name,**status['results'][name])
        except Exception as error:
            (directory/'failure.log').write_text(traceback.format_exc())
            status['failures'].append(dict(trial=name,error_type=type(error).__name__,message=str(error)))
            _event('d4_window512_quality_trial_failed',**status['failures'][-1])
            atomic_json(status_path,status)
            raise
        atomic_json(status_path,status)
        torch.cuda.empty_cache()


def dataset_checkpoints(parent, trial_ids):
    from rhpr.offline_runtime import resolve_dataset_directory

    if any(not name.replace('_', '').isalnum() for name in trial_ids):
        raise ValueError('Dataset continuation requires valid trial IDs')
    expected = {'source-config.json', 'suite-results.json'}
    expected.update(f'trials/{name}/{file}' for name in trial_ids for file in (
        'generator-best.pt', 'generator-last.pt', 'training-curves.json', 'training-selection.json'))
    files = parent['files']
    if files.keys() != expected:
        raise ValueError('Dataset continuation has unexpected file pins')
    root = resolve_dataset_directory(parent['dataset_path'])
    for name, metadata in files.items():
        path = root / name
        if (not path.is_file() or path.stat().st_size != metadata['size_bytes']
                or file_sha256(path) != metadata['sha256']):
            raise ValueError(f'Continuation dataset file differs from its pin: {name}')
    return root


def resolve_checkpoints(continuation, trials):
    from rhpr.gr.pair_test import locate_parent

    requested = {trial['id']: trial for trial in trials}
    parents = continuation.get('parents', [{**continuation, 'trial_ids': list(requested)}])
    checkpoints = {}
    for spec in parents:
        parent = spec['parent']
        if 'dataset_path' in parent:
            root = dataset_checkpoints(parent, spec['trial_ids'])
            previous = json.loads((root/'source-config.json').read_text())
        else:
            root = locate_parent(parent)
            previous = json.loads((root/'run-manifest.json').read_text())['config']
        previous_trials = {trial['id']: trial for trial in previous['trials']}
        epoch = spec['epoch']
        for trial_id in spec['trial_ids']:
            if (trial_id not in requested or trial_id in checkpoints
                    or previous_trials.get(trial_id) != requested[trial_id]
                    or epoch > previous['training']['max_epochs']):
                raise ValueError(f'The source epoch or attention route differs for {trial_id}')
            directory = root/'trials'/trial_id
            if epoch != previous['training']['max_epochs']:
                selection = json.loads((directory/'training-selection.json').read_text())
                reasons = {'early_stopping'}
                if previous.get('history_length_sweep') and 'history_tokens' in requested[trial_id]:
                    reasons.add('time_budget')
                if selection['training_epochs'] != epoch or selection['stopping_reason'] not in reasons:
                    raise ValueError(f'The continuation must use the actual stopping epoch for {trial_id}')
            for name in ('generator-best.pt', 'generator-last.pt'):
                path = directory/name
                if not path.is_file() or path.stat().st_size < 1_000_000:
                    raise FileNotFoundError(f'Missing training state for {trial_id}: {name}')
            checkpoints[trial_id] = dict(directory=str(directory), epoch=epoch)
            if continuation.get('keep_source_schedule'):
                source_training = previous['training']
                checkpoints[trial_id]['schedule'] = {
                    name: source_training[name] for name in ('min_epochs', 'validation_interval', 'patience_epochs')
                    if name in source_training
                }
    if checkpoints.keys() != requested.keys():
        raise ValueError('Every resumed trial must have exactly one checkpoint source')
    return checkpoints


def run_latency_profile(plan):
    import transformers
    from rhpr.gr.d4_window512 import benchmark_inference
    from rhpr.gr.ml1m_devices import check_worker

    config = plan['config']
    check_worker({'execution': {**config['execution'], 'worker_devices': ['cuda:0'], 'kaggle_gpu': 'T4'}},
                 transformers.__version__)
    torch.set_num_threads(1)
    if config['latency_profile'].get('cache_grid'):
        from rhpr.gr.d4_cache_grid import run_grid
        return run_grid(plan, dataset_input)
    trial = config['trials'][0]
    cases, index, width = dataset_input(trial['dataset'], plan)
    model = build_full_decoder(index.sids, {**config['generator'], 'codebook_size': width}, trial['seed'], plan['source']).cuda()
    path = Path(plan['checkpoints'][trial['id']]['directory'])/'generator-best.pt'
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    if checkpoint['config']['attention_route'] != trial:
        raise ValueError('Latency checkpoint does not match the registered attention route')
    profile = config['latency_profile']
    if checkpoint['epoch'] != profile.get('checkpoint_epoch', checkpoint['epoch']):
        raise ValueError('Latency checkpoint does not match the registered best epoch')
    model.load_state_dict(checkpoint['model'])
    report = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, precision='fp32',
                  history_tokens=512, beam_width=model.top_k_for_generation,
                  checkpoint_trial=trial['id'], checkpoint_epoch=checkpoint['epoch'],
                  uncached_batch_sizes=profile.get('uncached_batch_sizes', []),
                  timings={})

    def report_batch(batch, phases):
        report['timings'][str(batch)] = phases
        atomic_json(Path(plan['output'])/'inference-latency.json', report)
        for phase, routes in phases.items():
            for route, metrics in routes.items():
                _event('d4_inference_latency', batch_size=int(batch), stage=phase, route=route,
                       gpu_p50_ms=metrics['gpu_p50_ms'], wall_p50_ms=metrics['wall_p50_ms'],
                       wall_p95_ms=metrics['wall_p95_ms'], peak_allocated_bytes=metrics['peak_allocated_bytes'],
                       extra_peak_bytes=metrics['extra_peak_bytes'],
                       **{name: metrics[name] for name in ('expand_gpu_p50_ms', 'reorder_gpu_p50_ms') if name in metrics})

    benchmark_inference(model, cases['validation'], index.sids, profile, on_batch=report_batch)


def method_profile_source(parent, output):
    if parent is None:
        return output
    input_root = Path(os.environ.get('RHPR_INPUT_ROOT', '/kaggle/input'))
    _, slug = parent['kernel'].split('/')
    for path in input_root.rglob('suite-results.json'):
        if slug in path.parts and file_sha256(path) == parent['suite_sha256']:
            return path.parent
    raise FileNotFoundError(f'Cannot find the pinned method results from {parent["kernel"]}')


@torch.inference_mode()
def run_method_profile(plan):
    import transformers
    from rhpr.gr.d4_window512 import assert_beam_parity
    from rhpr.gr.ml1m_devices import check_worker
    from rhpr.gr.ml1m_full_decoder import generate_next
    from rhpr.gr.yambda_blocked_prefill import measure

    check_worker({'execution': {'worker_devices': ['cuda:0'], 'kaggle_gpu': 'T4'}}, transformers.__version__)
    torch.set_num_threads(1)
    config = plan['config']
    spec, output = config['method_grid'], Path(plan['output'])
    source = method_profile_source(spec.get('profile_parent'), output)
    summary = json.loads((source/'suite-results.json').read_text())
    if summary['failures'] or summary['results'].keys() != {t['id'] for t in config['trials']}:
        raise ValueError('Prefill profiling requires the complete method grid')
    window = spec['window_tokens']
    report = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, precision='fp32',
                  history_tokens=512, window_tokens=window, datasets={})
    for dataset in spec.get('datasets', ('yambda', 'kuai')):
        cases, index, width = dataset_input(dataset, plan)
        models, checkpoints = {}, {}
        for method in ('sid', 'conv'):
            trial = next(t for t in config['trials'] if t['dataset'] == dataset
                         and t['method'] == method and t['seed'] == config['seed'])
            model = build_full_decoder(index.sids, {**config['generator'], 'codebook_size': width},
                                       trial['seed'], plan['source'])
            if method == 'conv':
                enable_history_conv(model, window)
            path = source/'trials'/trial['id']/'generator-best.pt'
            checkpoint = torch.load(path, map_location='cpu', weights_only=False)
            selected = summary['results'][trial['id']]
            if (checkpoint['config']['attention_route'] != trial or checkpoint['epoch'] != selected['best_epoch']
                    or checkpoint['validation']['ndcg@10'] != selected['validation_ndcg10']):
                raise ValueError(f'Prefill checkpoint does not match {trial["id"]}')
            model.load_state_dict(checkpoint['model'])
            models[method] = model.cuda().eval()
            checkpoints[method] = dict(trial=trial['id'], epoch=checkpoint['epoch'])
        timings, generation_timings = {}, {}
        for batch_size in spec['batch_sizes']:
            batch = _model_batch(*(a[:batch_size] for a in cases['validation']), index.sids, 'cuda:0')
            inputs = [batch[key] for key in ('input_ids', 'attention_mask_encoder', 'user_id')]
            sid_tape, sid_mask = embed_prefix(models['sid'], *inputs)
            conv_tape, conv_mask = embed_prefix(models['conv'], *inputs)
            prefill = partial(eval_prefill, cache_only=True)
            calls = {
                'sa': partial(prefill, models['sid'], sid_tape, sid_mask, window=None, tiled=False),
                'swa': partial(prefill, models['sid'], sid_tape, sid_mask, window=window, tiled=True),
                'sid': partial(prefill, models['sid'], sid_tape, sid_mask, window=window, tiled=True, method='sid'),
                'conv': partial(prefill, models['conv'], conv_tape, conv_mask, window=window, tiled=False, method='conv'),
            }
            results = measure(calls, spec['iterations'], spec['warmup'])
            timings[str(batch_size)] = with_peak_memory(calls, results, 'cuda:0')
            if spec.get('generation_latency'):
                args = (batch['attention_mask_encoder'], batch['input_ids'], batch['user_id'])
                routes = {
                    'sa': (models['sid'], dict(window=None, tiled=False)),
                    'swa': (models['sid'], dict(window=window, tiled=True)),
                    'sid': (models['sid'], dict(window=window, tiled=True, method='sid')),
                    'conv': (models['conv'], dict(window=window, tiled=False, method='conv')),
                }
                calls = {}
                for name, (model, settings) in routes.items():
                    generate = partial(generate_next, model, *args,
                                       history_prefill=partial(eval_prefill, **settings))
                    legacy = generate(shared_beam_cache=False)
                    shared = partial(generate, shared_beam_cache=True)
                    assert_beam_parity(shared(), legacy, name, batch_size)
                    calls[name] = shared
                results = measure(calls, spec['iterations'], spec['warmup'])
                generation_timings[str(batch_size)] = with_peak_memory(calls, results, 'cuda:0')
                for name, row in generation_timings[str(batch_size)].items():
                    _event('d4_method_generation', dataset=dataset, batch_size=batch_size, method=name,
                           **{key: value for key, value in row.items() if key != 'samples_ms'})
        report['datasets'][dataset] = dict(checkpoints=checkpoints, timings=timings)
        if generation_timings:
            report['datasets'][dataset]['generation_timings'] = generation_timings
        atomic_json(output/'method-prefill.json', report)
        for batch, routes in timings.items():
            for method, row in routes.items():
                _event('d4_method_prefill', dataset=dataset, batch_size=int(batch), method=method,
                       **{key: value for key, value in row.items() if key != 'samples_ms'})


@torch.inference_mode()
def run_history_length_profile(plan):
    from rhpr.gr.yambda_blocked_prefill import measure

    torch.set_num_threads(1)
    config = plan['config']
    history_lengths = config['history_length_sweep'].get('profile_history_tokens', (512, 1024, 2048))
    output = Path(plan['output'])
    selections = json.loads((output / 'suite-results.json').read_text())['results']
    results = {}
    for dataset in config['history_length_sweep']['case_sha256']:
        cases, index, width = dataset_input(dataset, plan)
        contexts, users, targets = cases['validation']
        models = {}
        for trial in config['trials']:
            if trial['dataset'] != dataset:
                continue
            name = trial['id']
            path = output / 'trials' / name / 'generator-best.pt'
            checkpoint = torch.load(path, map_location='cpu', weights_only=False)
            if (checkpoint['config']['attention_route'] != trial
                    or checkpoint['epoch'] != selections[name]['best_epoch']):
                raise ValueError(f'Unexpected checkpoint for {name}')
            model = build_full_decoder(index.sids, {**config['generator'], 'codebook_size': width},
                                       trial['seed'], plan['source'])
            model.load_state_dict(checkpoint['model'])
            models[name] = model.cuda().eval()
            configure_prediction(model, trial['window'], trial['tiled_eval'], shared_beam_cache=True)
        for length in history_lengths:
            cropped = contexts[:, -(length // index.sid_length):]
            for batch_size in (1, 16):
                batch = _model_batch(cropped[:batch_size], users[:batch_size], targets[:batch_size],
                                     index.sids, 'cuda:0')
                inputs = dict(attention_mask=batch['attention_mask_encoder'],
                              input_ids=batch['input_ids'], user_id=batch['user_id'])
                calls = {name: partial(model.generate, **inputs) for name, model in models.items()}
                timings = with_peak_memory(calls, measure(calls, 16, 3), 'cuda:0')
                for name, row in timings.items():
                    results[f'{name}_n{length}_b{batch_size}'] = row
                    _event('d4_long_history_generation', trial=name, history_tokens=length,
                           batch_size=batch_size, **{k: v for k, v in row.items() if k != 'samples_ms'})
                atomic_json(output / 'history-length-generation.json', results)


def run(config, output):
    from rhpr.gr.ae_suite import assignments, launch_workers
    from rhpr.gr.ml1m_window_tiger import prepare_window_runtime
    from rhpr.gr.pair_test import locate_parent
    from rhpr.offline_runtime import resolve_dataset_directory

    from rhpr.gr.ml1m_devices import assignments_for, devices_for

    continuation = config.get('continuation')
    sweep = config.get('item_window_sweep')
    methods = config.get('method_grid')
    long_history = config.get('history_length_sweep')
    cache_grid = config.get('latency_profile', {}).get('cache_grid')
    long_histories = None
    if long_history:
        levels = {'yambda': 4, 'kuai': 8}
        datasets = tuple(long_history['case_sha256'])
        lengths, seeds = long_history['history_tokens'], long_history['seeds']
        profile_lengths = long_history.get('profile_history_tokens', (512, 1024, 2048))
        if (not datasets or set(datasets) - levels.keys()
                or (not cache_grid and set(long_history['dataset_training']) != set(datasets))
                or not lengths or not seeds or not set(lengths) <= {512, 768, 1024, 2048}
                or not profile_lengths or not set(profile_lengths) <= {512, 768, 1024, 2048}):
            raise ValueError('Expected paired Yambda and KuaiRecV2 long-history trials')
        expected = {(dataset, seed, window, length) for dataset in datasets for seed in seeds
                    for window in (None, 4 * levels[dataset]) for length in lengths}
        time_limits = long_history.get('trial_time_limits_seconds')
        if time_limits is not None and (time_limits.keys() != {trial['id'] for trial in config['trials']}
                                        or any(type(value) is not int or value <= 0 for value in time_limits.values())):
            raise ValueError('Long-history time limits must cover each trial with a positive number of seconds')
        if 'path' in long_history:
            long_histories = resolve_dataset_directory(long_history['path'])
        for trial in config['trials']:
            tiled = trial['window'] is not None
            if trial['tiled_train'] != tiled or trial['tiled_eval'] != tiled:
                raise ValueError('The SWA trials require tiled attention for training and evaluation')
    elif methods:
        datasets = tuple(methods.get('datasets', ('yambda', 'kuai')))
        sid_widths = {'yambda': 4, 'kuai': 8}
        if not datasets or len(set(datasets)) != len(datasets) or set(datasets) - sid_widths.keys():
            raise ValueError('Invalid method grid datasets')
        window = methods['window_tokens']
        expected = {(dataset, seed, window, method) for dataset in datasets
                    for seed in (101, 202) for method in ('sid', 'conv')}
        if window <= 0 or any(window % sid_widths[dataset] for dataset in datasets):
            raise ValueError('The shared window must contain a whole number of SIDs in each dataset')
    elif continuation and 'parents' in continuation:
        datasets = tuple(dict.fromkeys(trial['dataset'] for trial in config['trials']))
        if not datasets or set(datasets) - {'yambda','kuai'}:
            raise ValueError('Invalid attention continuation datasets')
        expected = None
    elif sweep:
        dataset, item_windows = sweep['dataset'], sweep['item_windows']
        if dataset not in ('yambda','kuai') or not item_windows or any(
                n not in (2,4,8,16,32) for n in item_windows) or len(set(item_windows)) != len(item_windows):
            raise ValueError('Invalid item-window sweep')
        datasets = (dataset,)
        levels = 4 if dataset == 'yambda' else 8
        windows = tuple(n*levels for n in item_windows)
        expected = {(dataset, seed, window) for seed in (101, 202) for window in windows}
    else:
        datasets = tuple(continuation.get('datasets', ('yambda','kuai'))) if continuation else ('yambda','kuai')
        if not datasets or len(set(datasets)) != len(datasets) or set(datasets) - {'yambda','kuai'}:
            raise ValueError('Invalid attention continuation datasets')
        windows = (None, 64) if continuation else (None, 32, 64)
        expected = {(dataset, seed, window) for dataset in datasets for seed in (101, 202) for window in windows}
    yambda = locate_parent(config['yambda']) if 'yambda' in datasets else None
    if long_history and 'yambda_listens' in long_history:
        from rhpr.gr.yambda_long_history import build_long_cases

        dataset_source = long_history['yambda_listens']
        source_root = resolve_dataset_directory(dataset_source['path'])
        long_histories = Path(config['resources']['scratch_path'])
        long_histories.mkdir(parents=True, exist_ok=True)
        arrays = build_long_cases(source_root / 'sequential/50m/listens.parquet', yambda,
                                  dataset_source['sha256'])
        np.savez_compressed(long_histories / 'yambda-long.npz', **arrays)
        del arrays
    kuai = None
    if 'kuai' in datasets:
        kuai = resolve_dataset_directory(config['kuai']['path'])/'kuai-window512.npz'
        if file_sha256(kuai)!=config['kuai']['sha256']:
            raise ValueError('KuaiRecV2 prepared cases differ from the pinned bytes')
    routes = {(t['dataset'], t['seed'], t['window'], t.get('history_tokens')) if long_history
              else (t['dataset'], t['seed'], t['window'], t['method']) if methods
              else (t['dataset'], t['seed'], t['window']) for t in config['trials']}
    if long_history and continuation:
        valid_routes = (bool(routes) and all(route[0] in datasets for route in routes)
                        and {route for route in routes if route[-1] is not None} <= expected)
    else:
        valid_routes = expected is None or routes == expected
    if len(routes) != len(config['trials']) or not valid_routes:
        raise ValueError('Unexpected attention routes, seeds or datasets')
    checkpoints = {}
    if continuation:
        limits = continuation.get('trial_time_limits_seconds')
        if limits is not None and (limits.keys() != {trial['id'] for trial in config['trials']}
                                   or any(type(value) is not int or value <= 0 for value in limits.values())):
            raise ValueError('Continuation time limits must cover each trial with positive seconds')
        checkpoints = resolve_checkpoints(continuation, config['trials'])
    source=prepare_window_runtime(config,output)
    latency_profile = config.get('latency_profile')
    cache_profile_only = latency_profile and latency_profile.get('profile_only', False)
    method_profile_only = methods and methods.get('profile_parent') is not None
    profile_only = cache_profile_only or method_profile_only
    if profile_only:
        slots = []
    elif config['execution'].get('colab_gpu'):
        slots = assignments_for(config, devices_for(config))
    else:
        slots = assignments(config, torch.cuda.device_count())
    plan_path=output/'window512-quality-plan.json'
    _write(plan_path,dict(config=config,source=str(source),output=str(output),
                          yambda=str(yambda),kuai=str(kuai),long_histories=str(long_histories),
                          checkpoints=checkpoints,assignments=slots))
    if latency_profile:
        from rhpr.gr.study_parallel import worker_environment

        subprocess.run([sys.executable, '-u', '-m', 'rhpr.gr.d4_window512_suite',
                        '--plan', str(plan_path), '--profile-latency'],
                       env=worker_environment(config, {'device': 'cuda:0'}), check=True)
        if cache_profile_only:
            report = json.loads((output/'inference-latency.json').read_text())
            if cache_grid:
                return {f'{route}_{metric}': value for route, row in report['results'].items()
                        for metric, value in row.items() if isinstance(value, (str, float, int))}
            return {f'b{batch}_{stage}_{route}_{metric}': values[metric]
                    for batch, stages in report['timings'].items()
                    for stage, routes in stages.items()
                    for route, values in routes.items()
                    for metric in ('wall_p50_ms', 'wall_p95_ms', 'extra_peak_bytes',
                                   'expand_gpu_p50_ms', 'reorder_gpu_p50_ms') if metric in values}
    if method_profile_only:
        summary = json.loads((method_profile_source(methods['profile_parent'], output)/'suite-results.json').read_text())
        atomic_json(output/'suite-results.json', summary)
    else:
        (output/'workers').mkdir()
        summary=launch_workers(plan_path,worker_module='rhpr.gr.d4_window512_suite',event_prefix='d4_window512_quality')
    profile_methods = methods and methods.get('profile_after_training', True)
    if profile_methods:
        from rhpr.gr.study_parallel import worker_environment

        subprocess.run([sys.executable, '-u', '-m', 'rhpr.gr.d4_window512_suite',
                        '--plan', str(plan_path), '--profile-methods'],
                       env=worker_environment(config, {'device': 'cuda:0'}), check=True)
    metrics = ('validation_ndcg10','warm_epoch_median_seconds','validation_seconds',
               'training_examples_per_epoch','optimizer_updates','amp_skipped_updates')
    if continuation:
        metrics += ('test_ndcg10','test_recall10','test_seconds','best_epoch','training_epochs',
                    'stopping_reason','continuation_optimizer_training_seconds')
    elif methods or long_history:
        metrics += ('test_ndcg10', 'test_recall10', 'best_epoch', 'training_epochs',
                    'stopping_reason', 'parameters')
    results = {f'{name}_{metric}': row[metric] for name, row in summary['results'].items() for metric in metrics}
    if long_history:
        from rhpr.gr.study_parallel import worker_environment

        subprocess.run([sys.executable, '-u', '-m', 'rhpr.gr.d4_window512_suite',
                        '--plan', str(plan_path), '--profile-history-lengths'],
                       env=worker_environment(config, {'device': 'cuda:0'}), check=True)
        timings = json.loads((output / 'history-length-generation.json').read_text())
        results.update({f'{route}_{metric}': row[metric] for route, row in timings.items()
                        for metric in ('wall_p50_ms', 'wall_p95_ms', 'extra_peak_bytes')})
    if profile_methods:
        profile = json.loads((output/'method-prefill.json').read_text())
        results.update({f'{dataset}_b{batch}_{method}_prefill_{metric}': row[metric]
                        for dataset, entry in profile['datasets'].items()
                        for batch, routes in entry['timings'].items()
                        for method, row in routes.items()
                        for metric in ('gpu_p50_ms', 'wall_p50_ms', 'wall_p95_ms', 'extra_peak_bytes')})
        if methods.get('generation_latency'):
            results.update({f'{dataset}_b{batch}_{method}_generation_{metric}': row[metric]
                            for dataset, entry in profile['datasets'].items()
                            for batch, routes in entry['generation_timings'].items()
                            for method, row in routes.items()
                            for metric in ('gpu_p50_ms', 'wall_p50_ms', 'wall_p95_ms', 'extra_peak_bytes')})
    return results


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--slot', type=int)
    mode.add_argument('--profile-latency', action='store_true')
    mode.add_argument('--profile-methods', action='store_true')
    mode.add_argument('--profile-history-lengths', action='store_true')
    args=parser.parse_args()
    plan = json.loads(args.plan.read_text())
    if args.profile_latency:
        run_latency_profile(plan)
    elif args.profile_methods:
        run_method_profile(plan)
    elif args.profile_history_lengths:
        run_history_length_profile(plan)
    else:
        run_worker(plan,args.slot)
