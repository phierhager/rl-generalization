"""Measure which reference-relative action directions a fitted trajectory log spans."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from confirmatory.study import file_hash, read_csv, read_json, write_csv
from wide_transfer import observation_latent_excitation_report as report
from wide_transfer.observation_binding_transfer_tasks import DISPATCH
from wide_transfer.observation_refit_transfer_tasks import POLARIZATION
from wide_transfer.scope_monitor_tasks import KEEP


study = report.study
FAMILIES = {family for family, _ in report.TARGETS} | {DISPATCH, POLARIZATION}


def directions(panel, family, law, data, commands, horizon, fitted):
    history, weights, blocks = fitted
    teacher = study.controls.PublicPolicy(panel.TASKS[family], law)
    reference = history.commands[KEEP]
    design, witness, selected = [], [], []
    for (observations, pressed, _), features in zip(data, blocks, strict=True):
        labels, choices, reachable = [], [], []
        memory = teacher.start(observations[0])
        for age, action in enumerate(pressed):
            if action in history.commands:
                labels.append(history.commands[teacher.action(memory, horizon - age)])
                choices.append(history.commands[action])
                reachable.append(observations[age] in history.readings.labels)
            if age + 1 < len(pressed):
                memory = teacher.advance(memory, action, observations[age + 1])
        predicted = np.where(reachable, (features @ weights).argmax(axis=1), reference)
        design.append((features.T @ history.actions[np.asarray(choices, dtype=int)] / horizon).ravel())
        witness.append((features.T @ (history.actions[labels] - history.actions[reference]) / horizon).ravel())
        selected.append((features.T @ (history.actions[predicted] - history.actions[reference]) / horizon).ravel())

    matrix = np.asarray(design)
    matrix -= matrix.mean(axis=0)
    _, singular, basis = np.linalg.svd(matrix, full_matrices=False)
    rank = int(sum(singular > np.finfo(float).eps * max(matrix.shape) * singular[0]))
    basis, singular = basis[:rank], singular[:rank]
    result = dict(design_rank=rank, dimensions=matrix.shape[1])
    for name, sample in (('witness', witness), ('candidate', selected)):
        direction = np.asarray(sample).mean(axis=0)
        total = direction @ direction
        projection = (basis @ direction)**2
        unseen = max(0., total - projection.sum())
        penalty = study.fitting.diagnostic.RIDGE
        scaled = float(np.sqrt(unseen / penalty + np.sum(projection / (penalty + singular**2))))
        result.update({f'{name}_direction_norm': float(np.sqrt(total)),
                       f'{name}_fraction_outside_design': float(unseen / total) if total else None,
                       f'{name}_ridge_radius': scaled,
                       f'{name}_predicted_contrast': float(direction @ weights.ravel())})
    return result


def replay(work):
    case, expected = work
    name, (family, law, draw) = case
    panel = import_module(name)
    recorded = []
    fit = study.fitting.fit_terminal

    def capture(data, commands, horizon, mode, vocabulary=None, representation=study.fitting.StreamHistory, supported=None):
        fitted = fit(data, commands, horizon, mode, vocabulary, representation, supported)
        recorded.append((sha256(json.dumps(data, separators=(',', ':'), allow_nan=False).encode()).hexdigest(),
                         directions(panel, family, law, data, commands, horizon, fitted)))
        return fitted

    with patch.object(study.fitting, 'fit_terminal', capture):
        rows = study.evaluate(case)
    arm_key = lambda row: (row['assignment'], row['representation'], row['evidence'])
    terminal = {arm_key(row): row for row in rows if row['evidence'] == study.TERMINAL}
    if ([{name: str(value) for name, value in row.items()} for row in rows] != expected
            or len(recorded) != len(terminal)):
        raise ValueError('direction attribution must reproduce every signed treatment record')
    results = []
    for (arm, row), (digest, metrics) in zip(terminal.items(), recorded, strict=True):
        if digest != row['fit_sha256']:
            raise ValueError('the measured direction must use exactly the original fitting episodes')
        results.append(dict(family=family, law=law, draw=draw, assignment=arm[0], representation=arm[1],
                            fit_sha256=digest, assessed_gain=row['gain'], **metrics))
    return results


def work(directory):
    receipt = read_json(directory / 'verification.json')
    if (receipt['registration'] != report.lock() or receipt['exact_replays'] != len(study.DRAWS) + 1
            or receipt['source_zip_count'] != receipt['exact_replays']):
        raise ValueError('require the complete independently replayed development study')
    sources = {int(row['draw']): row for row in read_csv(directory / 'verified-sources.csv')}
    for draw in study.DRAWS:
        path = directory / 'sources' / f'draw-{draw}.csv'
        if file_hash(path) != sources[draw]['csv_sha256']:
            raise ValueError('require the authenticated source shard')
        rows = read_csv(path)
        for case in study.cases(draw, 1):
            _, (family, law, _) = case
            if family in FAMILIES and law == 'observation':
                expected = [row for row in rows if (row['family'], row['law']) == (family, law)]
                yield case, expected


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--verified-report', type=Path, required=True)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    with ProcessPoolExecutor(max_workers=4) as workers:
        write_csv(args.output, [row for batch in workers.map(replay, work(args.verified_report)) for row in batch])
