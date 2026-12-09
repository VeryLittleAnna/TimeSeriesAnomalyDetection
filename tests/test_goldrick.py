import copy
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import numpy as np
import pandas as pd
import pytest
import yaml

from goldrick_protocol import run_protocol, smoke_config, validate_split
from loaders.goldrick import FEATURES, BATCH_FAULTS, GoldrickDataLoader
from loaders.tep_baseline import _to_windows


@pytest.fixture
def goldrick_csv(tmp_path):
    frames = []
    for batch in [*range(1, 31), *range(91, 101)]:
        rng = np.random.default_rng(batch)
        length = 160 + 10 * (batch % 3)
        labels = np.zeros(length, dtype=int)
        if batch >= 91:
            labels[40:51] = 1
            labels[100:121] = 1
        values = rng.normal(size=(length, 23)) + batch * .01 + labels[:, None] * 5
        frame = pd.DataFrame(values, columns=FEATURES)
        frame['batch_id'] = batch
        frame['time_h'] = np.arange(1, length + 1) * .2
        frame['fault_active'] = labels
        frame['control_ref'] = 0
        frame['pat_ref'] = 1
        frame['batch_fault'] = int(batch >= 91)
        frames.append(frame)
    path = tmp_path / 'process_23.csv'
    pd.concat(frames, ignore_index=True).to_csv(path, index=False)
    return path


@pytest.fixture
def config(goldrick_csv):
    return {
        'experiment': {'name': 'test_goldrick'},
        'data': {'dataset_type': 'goldrick', 'protocol': 'goldrick_fixed',
                 'data_path': str(goldrick_csv), 'window': 15, 'stride': 3,
                 'feature_mode': 'raw', 'train_batches': [1, 2],
                 'validation_batches': [3], 'calibration_batches': [4, 5],
                 'normal_test_batches': [6, 7], 'fault_test_batches': [91, 92]},
        'detectors': {'IsolationForest': [{'n_estimators': 10, 'random_state': 42}]},
        'evaluation': {'normal_quantile': .99},
        'output': {'results_path': 'unused'},
    }


def test_loader_keeps_variable_batches_and_label_endpoints(goldrick_csv):
    loader = GoldrickDataLoader(goldrick_csv)
    first, second = list(loader.iter_sequences([91, 92]))
    assert len(first.X) != len(second.X)
    windows, labels = _to_windows(first.X, first.y, 15, 1)
    np.testing.assert_array_equal(windows[0], first.X[:15].astype(np.float32))
    np.testing.assert_array_equal(labels, first.y[14:])
    assert labels[50 - 14] and not labels[51 - 14]
    assert first.metadata['fault_type'] == BATCH_FAULTS[91]


@pytest.mark.parametrize('bad', ['overlap', 'duplicate', 'faulty_train', 'boolean'])
def test_split_rejects_leakage_and_invalid_ids(config, bad):
    data = config['data']
    if bad == 'overlap':
        data['calibration_batches'] = [1]
    elif bad == 'duplicate':
        data['train_batches'] = [1, 1]
    elif bad == 'faulty_train':
        data['train_batches'] = [91]
    else:
        data['train_batches'] = [True]
    with pytest.raises(ValueError):
        validate_split(data)


@pytest.mark.parametrize('bad', ['missing', 'nan', 'time', 'label'])
def test_loader_rejects_invalid_data(goldrick_csv, bad):
    frame = pd.read_csv(goldrick_csv)
    if bad == 'missing':
        frame = frame.drop(columns='Fg')
    elif bad == 'nan':
        frame.loc[0, 'Fg'] = np.nan
    elif bad == 'time':
        frame.loc[1, 'time_h'] = frame.loc[0, 'time_h']
    else:
        frame.loc[0, 'fault_active'] = 1
    frame.to_csv(goldrick_csv, index=False)
    with pytest.raises(ValueError):
        GoldrickDataLoader(goldrick_csv)


@pytest.mark.parametrize('mode,window,width', [('raw', 1, 23), ('raw', 15, 345), ('stats', 15, 529)])
def test_fit_scalers_calibration_and_score_alignment(config, tmp_path, mode, window, width):
    config['data'].update(feature_mode=mode, window=window)
    folder = tmp_path / mode / str(window)
    _, summary, _ = run_protocol(config, folder)
    bundle = joblib.load(folder / 'model.joblib')
    source = pd.read_csv(config['data']['data_path'])
    training = source.loc[source.batch_id.isin([1, 2]), list(FEATURES)].to_numpy()
    np.testing.assert_allclose(bundle['scaler'].mean_, training.mean(axis=0))
    assert bundle['scaler'].n_samples_seen_ == len(training)
    assert (bundle['feature_scaler'] is not None) == (mode == 'stats')
    assert set(summary.n_features) == {width}
    calibration = pd.read_csv(folder / 'calibration_scores.csv')
    threshold = json.loads((folder / 'threshold.json').read_text())['threshold']
    assert set(calibration.batch_id) == {4, 5}
    assert threshold == pytest.approx(np.quantile(calibration.score, .99))
    scores = pd.read_csv(folder / 'scores.csv')
    assert set(scores.batch_id) == {6, 7, 91, 92}
    for batch, group in scores.groupby('batch_id'):
        raw = source.loc[source.batch_id == batch]
        np.testing.assert_array_equal(group.target, raw.fault_active.to_numpy()[window - 1::3])
        np.testing.assert_allclose(group.time_h, raw.time_h.to_numpy()[window - 1::3])
    actual_far = (scores.loc[scores.fault_type == 0, 'score'] > threshold).mean()
    np.testing.assert_allclose(summary.far, actual_far)


def test_test_values_do_not_change_fitted_scaler_or_threshold(config, tmp_path):
    run_protocol(config, tmp_path / 'before')
    frame = pd.read_csv(config['data']['data_path'])
    frame.loc[frame.batch_id.isin([6, 7, 91, 92]), list(FEATURES)] += 1000
    frame.to_csv(config['data']['data_path'], index=False)
    run_protocol(config, tmp_path / 'after')
    before = joblib.load(tmp_path / 'before' / 'model.joblib')
    after = joblib.load(tmp_path / 'after' / 'model.joblib')
    np.testing.assert_array_equal(before['scaler'].mean_, after['scaler'].mean_)
    assert before['threshold'] == after['threshold']


def test_lof_cannot_use_training_mode_for_new_batches(config, tmp_path):
    config['detectors'] = {'LocalOutlierFactor': [{'n_neighbors': 20, 'novelty': False}]}
    with pytest.raises(ValueError, match='novelty'):
        run_protocol(config, tmp_path / 'bad')


def test_nine_configs_are_distinct_and_smoke_preserves_full_settings():
    folder = Path(__file__).resolve().parents[1] / 'configs' / 'goldrick'
    configs = [yaml.safe_load(p.read_text()) for p in sorted(folder.glob('*.yaml'))]
    combinations = set()
    for config in configs:
        original = copy.deepcopy(config)
        validate_split(config['data'])
        smoke = smoke_config(config)
        validate_split(smoke['data'])
        assert config == original
        assert smoke['smoke'] is True
        assert smoke['data']['stride'] == 10
        assert len(smoke['data']['train_batches']) == 2
        combinations.add((config['data']['feature_mode'], config['data']['window'],
                          next(iter(config['detectors']))))
    assert len(configs) == len(combinations) == 9
