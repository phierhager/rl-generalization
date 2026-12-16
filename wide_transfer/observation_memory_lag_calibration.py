"""Replay terminal-return predictions on independently assessed policies."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from importlib import import_module
import json
from math import isclose
from pathlib import Path
from unittest.mock import patch

import numpy as np

from confirmatory.study import file_hash, read_csv, read_json, write_csv
from wide_transfer import observation_memory_lag_report as report


study = report.study
original = study.original


def design_vector(history, observations, commands, horizon):
    state = history.start(observations[0])
    width = history.features(state).size
    contrast = np.zeros((width, len(history.commands)))
    for index, command in enumerate(commands):
        if command in history.commands:
            contrast += np.outer(history.features(state), history.actions[history.commands[command]])
        if index + 1 < len(commands):
            state = history.advance(state, command, observations[index + 1])
    return (contrast / horizon).ravel()


def replay(work):
    case, expected = work
    name, (family, law, draw) = case
    panel = import_module(name)
    floor = panel.FAMILIES[family].baseline
    scale = panel.ceiling(family, law) - floor
    trial_class = original.binding.comparison.evidence.Trials
    samples = {}
    pending = None
    fit = original.fitting.fit_terminal
    gather = trial_class.gather
    labels = {original.fitting.StreamHistory: original.DECAY, original.OnsetMemory: original.MEMORY,
              original.LongerOnsetMemory: original.LONG}

    def record_fit(data, commands, horizon, mode, vocabulary=None, representation=original.fitting.StreamHistory,
                   supported=None):
        nonlocal pending
        fitted = fit(data, commands, horizon, mode, vocabulary, representation, supported)
        if supported is not None:
            raise ValueError('this replay measures the complete action-centered fit')
        history, weights, _ = fitted
        fitted_returns = np.asarray([raw for _, _, raw in data])
        design = np.asarray([design_vector(history, words, pressed, horizon) for words, pressed, _ in data])
        key = sha256(json.dumps(data, separators=(',', ':'), allow_nan=False).encode()).hexdigest(), labels[representation]
        pending = key, history, weights.ravel(), horizon, design.mean(axis=0), float(fitted_returns.mean()), 0
        return fitted

    def record_assessment(trials, policy, count, stage):
        nonlocal pending
        traces = gather(trials, policy, count, stage)
        if stage != 'assessment':
            return traces
        key, history, weights, horizon, center, intercept, assessor = pending
        evidence = (original.TERMINAL, original.TEACHER)[assessor]
        observations = original.binding.fitted.histories(traces)
        design = np.asarray([design_vector(history, words, pressed, horizon) for words, pressed, _ in observations])
        actual = (np.asarray([raw for _, _, raw in observations]) - floor) / scale
        forecast = (intercept + (design - center) @ weights - floor) / scale
        value = dict(assessment_resets=len(observations), fit_gain=(intercept-floor)/scale, forecast_gain=float(forecast.mean()),
                     assessed_gain=float(actual.mean()), forecast_residual=float((actual-forecast).mean()),
                     assessment_rmse=float(np.sqrt(np.mean((actual-forecast)**2))))
        previous = samples.setdefault((*key, evidence), value)
        if previous != value:
            raise ValueError('identical fitting evidence must reproduce its assessment forecasts')
        pending = key, history, weights, horizon, center, intercept, assessor + 1
        return traces

    with patch.object(original.fitting, 'fit_terminal', record_fit), patch.object(trial_class, 'gather', record_assessment):
        actual = study.compare(case)
    if [{field: str(value) for field, value in row.items()} for row in actual] != expected:
        raise ValueError('forecast attribution must reproduce the exact signed assessments')
    results = []
    for row in actual:
        if row['representation'] == original.DECAY:
            continue
        key = row['fit_sha256'], row['representation'], row['evidence']
        metrics = samples[key]
        if not isclose(metrics['assessed_gain'], row['gain'], abs_tol=1e-12):
            raise ValueError('the forecast sample must reproduce the signed policy gain')
        results.append(dict(family=family, law=law, draw=draw, logger=row['logger'], representation=row['representation'],
                            evidence=row['evidence'], fit_sha256=key[0], **metrics))
    return results


def roster(directory):
    verification = read_json(directory / 'verification.json')
    if verification['registration'] != report.lock() or verification['exact_replays'] != len(study.DRAWS) + 1:
        raise ValueError('require all independently replayed memory-lag draws')
    receipts = {int(row['draw']): row for row in read_csv(directory / 'verified-sources.csv')}
    for draw in study.DRAWS:
        path = directory / 'sources' / f'draw-{draw}.csv'
        if file_hash(path) != receipts[draw]['csv_sha256']:
            raise ValueError('use the original authenticated source archive')
        expected = read_csv(path)
        for case in original.cases(draw, 1):
            _, (family, law, _) = case
            if (family, law) in study.TARGETS:
                yield case, [row for row in expected if (row['family'], row['law']) == (family, law)]


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--verified-report', type=Path, required=True)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    with ProcessPoolExecutor(max_workers=4) as pool:
        write_csv(args.output, [row for batch in pool.map(replay, roster(args.verified_report)) for row in batch])
