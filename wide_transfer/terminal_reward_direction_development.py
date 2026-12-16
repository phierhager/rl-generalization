"""Test how much protected evidence fixes a candidate's additive return direction."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import additive_return_transition_development as model
from wide_transfer import command_readout_evidence_development as readouts
from wide_transfer.first_disagreement_comparison import protected


NAMESPACE = 'engineering-terminal-reward-direction'
DRAWS = range(2308340, 2308348)
FIT, VALIDATE, PROBES, ASSESS = (24, 48), 16, 4, 24
CASES = tuple(product((model.previous.FROST, model.previous.DELTA, readouts.CONVEYOR, readouts.FERMENTER),
                      ('dynamics', 'objective')))


def joint(summary):
    return np.column_stack(summary[:2])


def unseen_part(evidence, direction):
    _, values, axes = np.linalg.svd(evidence, full_matrices=False)
    identified = axes[values > 1e-10 * max(values[0], 1.)]
    return direction - identified.T @ (identified @ direction), len(identified)


def witness(fit, leaveout, target, radius):
    training = np.concatenate((fit, leaveout))
    origin = training.mean(axis=0)
    direction = target.mean(axis=0) - origin
    off_evidence, rank = unseen_part(training - origin, direction)
    width = np.linalg.norm(off_evidence)
    delta = radius * off_evidence / width if width > 1e-10 else np.zeros_like(off_evidence)
    discrepancy = float(np.max(np.abs((training - origin) @ delta)))
    if discrepancy > 1e-8:
        raise ValueError('the alternate reward directions must preserve every observed payout prediction')
    return direction, origin, delta, rank, float(width), discrepancy


def probe(panel, family, law, seed, policy, count):
    controller = model.previous.live.live.DeadlineController(policy)

    def collect(trials, _capability):
        evidence = trials.gather(controller, count, 'reward_direction_validation')
        return model.previous.live.live.histories(evidence)

    return protected(panel, family, law, seed, count, collect)


def evaluate(case):
    (family, law), draw = case
    panel = readouts.FAMILIES.get(family, model.previous.disclosed)
    seed = f'{NAMESPACE}:{family}:{law}:{draw}'
    credit = model.CREDIT.ordinary.credit
    (history, commands, fallback, horizon, _, charge), _ = credit.protected_scout(
        panel, (family, law, draw), f'{seed}:training', count=FIT[-1], with_witness=False)
    (reserved, _, _, _, _, _), _ = credit.protected_scout(
        panel, (family, law, draw), f'{seed}:validation', count=VALIDATE, with_witness=False)
    floor, span = panel.FAMILIES[family].baseline, panel.ceiling(family, law) - panel.FAMILIES[family].baseline
    observed = []
    for count in FIT:
        common = dict(family=family, law=law, draw=draw, fit=count, charge=sum(charge[:count]))
        logged = history[:count]
        layout = model.previous.live.select_layout(logged, commands, fallback)
        if layout is None:
            observed.append(dict(common, identified=False))
            continue
        feature = model.Features(layout, commands, horizon)
        train, validation = map(feature.summaries, (logged, reserved))
        if train is None or validation is None:
            observed.append(dict(common, identified=False))
            continue
        matrix, holdout = joint(train), joint(validation)
        weights, bias = model.fit_dual(matrix, train[-1])
        policy = model.previous.live.Policy(layout, weights[train[0].shape[1]:].reshape(-1, len(commands)), commands, fallback)
        logger = credit.returns.feedback.Uniform(commands, fallback, f'{seed}:review-uniform')
        assessment, _ = probe(panel, family, law, f'{seed}:assessment', policy, ASSESS)
        targeted, target_charge = probe(panel, family, law, f'{seed}:review', policy, PROBES)
        randomized, random_charge = probe(panel, family, law, f'{seed}:review', logger, PROBES)
        if target_charge != random_charge:
            raise ValueError('both review arms must use the same interaction budget')
        assessed, direct, ordinary = map(feature.summaries, (assessment, targeted, randomized))
        if assessed is None or direct is None or ordinary is None:
            observed.append(dict(common, identified=False))
            continue
        target = joint(assessed)
        drift, origin, delta, rank, radius, agreement = witness(
            matrix, holdout, target, np.linalg.norm(weights))
        evidence = np.concatenate((matrix, holdout))
        ordinary_projection, _ = unseen_part(np.concatenate((evidence, joint(ordinary))) - origin, drift)
        direct_projection, _ = unseen_part(np.concatenate((evidence, joint(direct))) - origin, drift)
        predicted = bias + target @ weights
        change = (target - origin) @ delta
        plausible = tuple((mean(np.clip(part, 0., 1.)) - floor) / span
                          for part in (predicted - change, predicted, predicted + change))
        observed.append(dict(common, identified=True, rank=rank, observed_features=matrix.shape[1],
                             measured_gain=(mean(assessed[-1]) - floor) / span, nominal_gain=plausible[1],
                             lower_witness=plausible[0], upper_witness=plausible[2], logged_agreement=agreement,
                             null_radius=radius, after_random=float(np.linalg.norm(ordinary_projection)),
                             after_direct=float(np.linalg.norm(direct_projection)), direct_charge=target_charge))
    return observed


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--workers', type=int, default=4)
    cli.add_argument('--smoke', action='store_true')
    args = cli.parse_args()
    off, _ = unseen_part(np.asarray(((1., 1.), (2., 2.))), np.asarray((1., -1.)))
    assert np.allclose(off, (1., -1.))
    roster = product(CASES, DRAWS[:1] if args.smoke else DRAWS)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for group in pool.map(evaluate, roster) for row in group])
