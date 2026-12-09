import argparse
import copy
import json
import logging
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.ensemble import IsolationForest
from sklearn.metrics import auc, precision_recall_curve, roc_auc_score
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

from loaders.goldrick import FEATURES, FAULT_TYPES, GoldrickDataLoader, sha256_file
from loaders.tep_baseline import _to_windows, _window_statistics


def validate_split(data):
    names = ('train_batches', 'validation_batches', 'calibration_batches',
             'normal_test_batches', 'fault_test_batches')
    used = set()
    for name in names:
        batches = data.get(name)
        if not isinstance(batches, list) or not batches or any(type(b) is not int for b in batches):
            raise ValueError(f'{name} must be a nonempty list of integer batch IDs')
        allowed = range(91, 101) if name == 'fault_test_batches' else range(1, 31)
        if len(set(batches)) != len(batches) or not set(batches) <= set(allowed):
            raise ValueError(f'{name}: invalid or duplicate batch IDs')
        if used.intersection(batches):
            raise ValueError('Goldrick splits must not share batches')
        used.update(batches)


def metric_row(frame, threshold):
    labels = frame.target.to_numpy(dtype=bool)
    scores = frame.score.to_numpy(dtype=float)
    alert = scores > threshold
    tp, fp = int(np.sum(alert & labels)), int(np.sum(alert & ~labels))
    fn, tn = int(np.sum(~alert & labels)), int(np.sum(~alert & ~labels))
    precision = tp / (tp + fp) if tp + fp else 0.
    recall = tp / (tp + fn) if tp + fn else np.nan
    normal = frame.fault_type.to_numpy() == 0
    pr, rc, _ = precision_recall_curve(labels, scores)
    return {
        'far': float(alert[normal].mean()), 'fdr': recall, 'precision': precision,
        'recall': recall, 'f1_score': 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.,
        'roc_auc': float(roc_auc_score(labels, scores)), 'pr_auc': float(auc(rc, pr)),
        'tp': tp, 'fp': fp, 'tn': tn, 'fn': fn, 'n_samples': len(frame),
        'n_positive': int(labels.sum()),
    }


def run_protocol(config, output, logger=None):
    logger = logger or logging.getLogger(__name__)
    data = config['data']
    if data.get('protocol') != 'goldrick_fixed' or data.get('dataset_type') != 'goldrick':
        raise ValueError('Expected goldrick dataset and goldrick_fixed protocol')
    validate_split(data)
    if config.get('autoencoder') or config.get('mode', 'retrain') != 'retrain':
        raise ValueError('Goldrick baseline protocol supports detector fitting without an autoencoder')
    window, stride = data.get('window', 1), data.get('stride', 1)
    if type(window) is not int or type(stride) is not int or window < 1 or stride < 1:
        raise ValueError('window and stride must be positive integers')
    mode = data.get('feature_mode', 'raw')
    if mode not in ('raw', 'stats') or (mode == 'stats' and window < 2):
        raise ValueError('Expected raw features or stats with window >= 2')
    quantile = config.get('evaluation', {}).get('normal_quantile', .99)
    if not 0 < quantile < 1:
        raise ValueError('normal_quantile must be between zero and one')
    factories = {'IsolationForest': IsolationForest, 'LocalOutlierFactor': LocalOutlierFactor,
                 'OneClassSVM': OneClassSVM}
    trials = [(name, params) for name, grid in config['detectors'].items() for params in grid]
    if len(trials) != 1 or trials[0][0] not in factories:
        raise ValueError('Each Goldrick config must contain exactly one supported detector trial')
    name, options = trials[0]
    params = dict(options)
    if name == 'LocalOutlierFactor':
        if params.get('novelty', True) is not True:
            raise ValueError('Goldrick requires LOF novelty=True')
        params['novelty'] = True
    source = GoldrickDataLoader(data['data_path'])
    partitions = {key: list(source.iter_sequences(data[key])) for key in (
        'train_batches', 'calibration_batches', 'normal_test_batches', 'fault_test_batches')}
    list(source.iter_sequences(data['validation_batches']))
    scaler = StandardScaler()
    for sequence in partitions['train_batches']:
        scaler.partial_fit(sequence.X)

    def transform(sequence):
        values, labels = _to_windows(scaler.transform(sequence.X), sequence.y, window, stride)
        if not len(labels):
            raise ValueError(f'{sequence.sequence_id} is shorter than the window')
        values = _window_statistics(values) if mode == 'stats' else values.reshape(len(values), -1)
        if not np.isfinite(values).all():
            raise ValueError(f'{sequence.sequence_id}: nonfinite features')
        return values, labels

    training = np.concatenate([transform(sequence)[0] for sequence in partitions['train_batches']])
    feature_scaler = StandardScaler().fit(training) if mode == 'stats' else None
    if feature_scaler is not None:
        training = feature_scaler.transform(training)
    if name == 'LocalOutlierFactor' and params.get('n_neighbors', 20) >= len(training):
        raise ValueError('LOF n_neighbors must be smaller than the training sample count')
    estimator = factories[name](**params)
    logger.info('Goldrick %s %s: fitting %d windows with %d features', name, mode, *training.shape)
    estimator.fit(training)

    def score_sequences(sequences):
        frames = []
        for sequence in sequences:
            values, labels = transform(sequence)
            if feature_scaler is not None:
                values = feature_scaler.transform(values)
            scores = -np.asarray(estimator.decision_function(values), dtype=np.float64)
            if scores.shape != labels.shape or not np.isfinite(scores).all():
                raise ValueError('Invalid detector scores')
            frames.append(pd.DataFrame({
                'batch_id': sequence.metadata['batch_id'],
                'fault_type': sequence.metadata['fault_type'],
                'time_h': sequence.timestamps[window - 1::stride],
                'target': labels.astype(int), 'score': scores,
            }))
        return pd.concat(frames, ignore_index=True)

    calibration = score_sequences(partitions['calibration_batches'])
    threshold = float(np.quantile(calibration.score, quantile))
    test = score_sequences(partitions['normal_test_batches'] + partitions['fault_test_batches'])
    test['prediction'] = (test.score > threshold).astype(int)
    normal = test.fault_type == 0
    rows = []
    for fault in ('all', *sorted(set(test.loc[~normal, 'fault_type']))):
        subset = test if fault == 'all' else test.loc[normal | (test.fault_type == fault)]
        rows.append({
            'anomaly_number': fault, 'fault_type': 'all' if fault == 'all' else FAULT_TYPES[fault],
            'detector': name, 'trial_id': 0, 'dataset_type': 'goldrick', 'encoder_type': 'none',
            'feature_mode': mode, 'score_type': 'detector', 'window_size': window, 'window': window,
            'stride': stride, 'smoke': bool(config.get('smoke', False)),
            'model_params': json.dumps(params, sort_keys=True), 'optimal_thr': threshold,
            'normal_quantile': quantile, 'n_train': len(training), 'n_features': training.shape[1],
            **metric_row(subset, threshold),
        })
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    summary = pd.DataFrame(rows)
    summary.to_csv(output / 'summary.csv', index=False)
    calibration.to_csv(output / 'calibration_scores.csv', index=False)
    test.to_csv(output / 'scores.csv', index=False)
    joblib.dump({'estimator': estimator, 'scaler': scaler, 'feature_scaler': feature_scaler,
                 'features': FEATURES, 'window': window, 'stride': stride,
                 'feature_mode': mode, 'threshold': threshold}, output / 'model.joblib')
    (output / 'threshold.json').write_text(json.dumps({
        'threshold': threshold, 'comparison': 'score > threshold', 'quantile': quantile,
        'calibration_batches': data['calibration_batches'], 'n_calibration': len(calibration),
        'calibration_far': float((calibration.score > threshold).mean()),
    }, indent=2) + '\n')
    (output / 'manifest.json').write_text(json.dumps({
        'protocol': 'goldrick_fixed', 'schema_version': 1, 'smoke': bool(config.get('smoke', False)),
        'data_sha256': sha256_file(source.path), 'features': FEATURES,
        'split': {key: value for key, value in data.items() if key.endswith('_batches')},
        'far_definition': 'False-positive fraction on separate normal test batches',
        'ranking_and_f1_labels': 'Original endpoint Fault_ref; zero labels after intervention retained',
        'config': config,
    }, indent=2) + '\n')
    pivot = summary.pivot(index='anomaly_number', columns='detector', values='pr_auc')
    logger.info('Saved Goldrick results to %s', output)
    return output, summary, pivot


def smoke_config(config):
    config = copy.deepcopy(config)
    data = config['data']
    for key in ('train_batches', 'calibration_batches', 'normal_test_batches'):
        data[key] = data[key][:2]
    data['fault_test_batches'] = [91, 92, 93, 94]
    data['stride'] = 10
    config['smoke'] = True
    for options in config['detectors'].get('IsolationForest', []):
        options['n_estimators'] = min(options.get('n_estimators', 100), 20)
    return config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('config', type=Path)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--output-root', type=Path)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    if args.smoke:
        config = smoke_config(config)
    root = args.output_root or Path('results/goldrick_smoke' if args.smoke else config['output']['results_path'])
    output = root / (datetime.now().strftime('%Y-%m-%d_%H-%M-%S_%f') + '_' + config['experiment']['name'])
    output.mkdir(parents=True, exist_ok=False)
    (output / 'config.yaml').write_text(yaml.safe_dump(config, sort_keys=False))
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
    _, summary, _ = run_protocol(config, output)
    print(summary.to_string(index=False))


if __name__ == '__main__':
    main()
