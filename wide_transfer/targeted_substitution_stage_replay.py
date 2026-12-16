"""Retrospectively attribute first-shard ranking checks without changing an arm."""

import argparse
from hashlib import sha256
from itertools import product
from pathlib import Path
from statistics import mean

import numpy as np

from confirmatory.study import file_hash, read_csv, read_json, write_csv
from wide_transfer import logged_feedback, targeted_substitution as ranker, targeted_substitution_control as study
from wide_transfer.logged_feedback_control import logged_trials


def diagnose(samples):
    if len(samples) < 48:
        return 'evidence_count', (0., 0.), False
    values, rewards = (np.asarray(column) for column in zip(*samples, strict=True))
    center = values.mean(axis=0)
    feature = np.clip((values - center) / np.maximum(.025, values.std(axis=0)), -5., 5.)
    rejected, coefficients, lift = [], [], []
    for offset in (0, 1):
        training, validation = feature[offset::2], feature[1 - offset::2]
        training_credit, validation_credit = rewards[offset::2], rewards[1 - offset::2]
        normal = training.T @ training + 2. * np.eye(training.shape[1])
        coefficient = np.linalg.solve(normal, training.T @ (training_credit - training_credit.mean()))
        score = validation @ coefficient
        gate = score >= np.median(score)
        degenerate = min(int(gate.sum()), int((~gate).sum())) < 6
        delta = float(validation_credit[gate].mean() - validation_credit[~gate].mean()) if gate.any() and (~gate).any() else 0.
        lift.append(delta)
        rejected.append('degenerate_split' if degenerate else 'nonpositive_lift' if delta <= 0 else None)
        coefficients.append(coefficient)
    score = np.min(feature @ np.stack(coefficients, axis=1), axis=1)
    accepted = float(np.mean(score >= np.median(score)))
    reason = next((value for value in rejected if value), 'passes' if .2 <= accepted <= .8 else 'degenerate_acceptance')
    return reason, lift, bool(np.ptp(rewards) == 0.)


def report(family, source, output):
    original_path, = source.rglob(f'{family}-0.csv')
    expected = tuple(product(study.DRAWS[::study.SHARDS], study.panel.regimes(family)))
    receipt = dict(lock=study.lock(), rows=len(expected) * len(study.ARMS), sha256=file_hash(original_path))
    if read_json(original_path.with_suffix('.json')) != receipt:
        raise ValueError(f'the original source is missing its registered receipt for {family}')
    original = {(int(row['draw']), row['regime']): row for row in read_csv(original_path) if row['arm'] == 'ranked_half'}
    if set(original) != set(expected):
        raise ValueError(f'the original partition is incomplete for {family}')
    rows = []
    for draw, law in expected:
        seed = f'targeted-substitution:{family}:{draw}'
        interface, archive, training_losses = logged_trials(family, law, seed, 'witness')
        key = int.from_bytes(sha256(f'features:{seed}'.encode()).digest()[:8], 'big')
        candidate, labels = logged_feedback.fit(archive, interface, 'kernel', key)
        samples, losses, cost = study.probe(family, law, seed, candidate, mean(trial.returned for trial in archive))
        rank = ranker.fit(samples)
        reason, lift, constant = diagnose(samples)
        observed = original[draw, law]
        if (labels != int(observed['labels']) or len(samples) != int(observed['probes']) or cost != int(observed['probe_cost'])
                or training_losses + losses != int(observed['training_losses'])
                or (rank is not None) != (observed['ranking_available'] == 'True')
                or (rank is not None) != (reason == 'passes')):
            raise ValueError(f'replay disagrees with the verified original on {family}, {law}, {draw}')
        rows.append(dict(family=family, regime=law, draw=draw, probes=len(samples), reason=reason,
                         first_fold_lift=lift[0], second_fold_lift=lift[1], constant_credit=constant))
    output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(output, rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--family', required=True, choices=study.panel.WITNESSES)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--output', type=Path, required=True)
    report(**vars(parser.parse_args()))
