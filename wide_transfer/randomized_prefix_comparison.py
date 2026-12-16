"""Use a shared public prefix to adjust randomized complete-policy comparisons."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean
from unittest.mock import patch

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import pair_rank_renewal_development as renewal


NAMESPACE = 'disclosed-prefix-adjusted-pair-comparison'
TRIALS, ASSESSMENT, BUDGETS = 48, 128, (8, 16, 32, 48)
pair, selection, model = renewal.pair, renewal.selection, renewal.model


def prediction(policy, words, pressed, center):
    state = policy.start(words[0])
    for word, command, after in zip(words[:-1], pressed, words[1:], strict=True):
        if word == policy.roles[0]:
            counts = model.encode(state[2])
            projected = policy.similarity @ ((1 + policy.traces @ counts) * policy.weights)
            return float(np.clip(center + projected.max(), 0., 1.))
        state = policy.advance(state, command, after)
    return center


def estimate(outcomes, forecasts, assignments):
    sign = np.where(assignments, 1., -1.)
    baseline, adjusted = forecasts[:, 0], forecasts[:, 1:]
    selected = np.where(assignments, adjusted[:, 0], adjusted[:, 1])
    direct = 2 * sign * (outcomes - baseline)
    residual = adjusted[:, 0] - adjusted[:, 1] + 2 * sign * (outcomes - selected)
    return dict(constant=float(direct.mean()), contextual=float(residual.mean()),
                constant_variance=float(direct.var(ddof=1)), contextual_variance=float(residual.var(ddof=1)))


def evaluate_on(design, identity, namespace=NAMESPACE, *, details=False):
    family, law, draw = identity
    seed = f'{namespace}:{family}:{draw}'
    centers = []
    original = model.fit

    def capture(data, roles, fallback):
        fitted = original(data, roles, fallback)
        if fitted is not None:
            centers.append(mean(gain for _, _, gain in data))
        return fitted

    with patch.object(model, 'fit', capture):
        rules, fitted = renewal.discover(design, family, seed)
    base = dict(family=family, law=law, draw=draw, fitting_charge=fitted, fitted=bool(rules))
    if not rules:
        return [dict(base, comparisons=budget) for budget in BUDGETS]
    independent, assessment = renewal.values(design, family, law, rules, f'{seed}:assessment', ASSESSMENT)
    additive, joint = renewal.PAIRS
    score = independent[0][2]
    direction = score[joint] - score[additive]
    if details:
        base.update(joint_gain=score[joint], additive_gain=score[additive])

    world = design.Episodes(family, law, 0, f'{seed}:comparison')
    try:
        capability, reference = world.pressure_capability(), design.reference(world)
        trials = renewal.live.evidence.Trials(world, capability, TRIALS * (world.interface.horizon + 1),
                                              world.baseline, lambda _: world.raw)
        actors = {arm: pair.restore(None, reference, world.interface.horizon, value) for arm, value in rules.items()}
        rng = Random(f'{seed}:assignment')
        assignments = np.asarray([bool(rng.getrandbits(1)) for _ in range(TRIALS)])
        center, = centers
        width = design.ceiling(family, law) - trials.floor
        baseline = (center - trials.floor) / width
        predictions = np.empty((TRIALS, 3))
        outcomes = np.empty(TRIALS)
        with patch.object(world, 'discovery_scope', True):
            for index, chose_joint in enumerate(assignments):
                current = joint if chose_joint else additive
                record = trials.gather(actors[current], 1, 'randomized_complete_pair_comparison')
                if len(record) != 1:
                    raise ValueError('every randomized comparison must finish within its protected scope')
                (words, commands, payout), = renewal.live.histories(record)
                forecast = np.asarray([prediction(actors[name].base.local, words, commands, center)
                                       for name in (joint, additive)])
                predictions[index, 0] = baseline
                predictions[index, 1:] = np.clip((forecast - trials.floor) / width, 0., 1.)
                outcomes[index] = (payout - trials.floor) / width
        charged = world.spent
    finally:
        world.close()

    return [dict(base, comparisons=budget, direction=direction, assessed=assessment, measured=charged,
                 **estimate(outcomes[:budget], predictions[:budget], assignments[:budget])) for budget in BUDGETS]


def evaluate(identity):
    design = selection.earlier if identity[0] == selection.GRAPH else selection.recent
    return evaluate_on(design, identity)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--first-draw', type=int, required=True)
    parser.add_argument('--draws', type=int, default=12)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    cases = product((selection.GRAPH, selection.SPECTROMETRY), ('stationary', 'dynamics', 'objective'),
                    range(args.first_draw, args.first_draw + args.draws))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for group in pool.map(evaluate, cases) for row in group])
