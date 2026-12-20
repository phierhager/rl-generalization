"""Compute first-visit risk for harmful alternatives on unseen reading and command pairs."""

import argparse
from pathlib import Path

import numpy as np

from confirmatory.study import write_json
from wide_transfer import cyclic_scope_development as engineering
from wide_transfer import phase_guard_value as phase


def branches(policy, known, observed, *, raw_guard):
    size = len(engineering.MOVES)
    modes = []
    for code in (phase.PULSE_CODE, phase.HIDDEN_CODE):
        raw = np.broadcast_to(code, engineering.SHAPE)
        chosen = policy[engineering.RELATIVE]
        if raw_guard:
            chosen = np.where(np.isin(raw, known), chosen, size - 1)
        pair = raw * size + chosen
        unfamiliar = (chosen != size - 1) & ~np.isin(pair, observed)
        next_phase = np.take_along_axis(phase.NEXT, chosen[None, ...], axis=0)[0]
        modes.append((pair, unfamiliar, next_phase))
    return modes


def first_visit(modes):
    pairs = np.unique(np.concatenate([pair[unfamiliar] for pair, unfamiliar, _ in modes]))
    if not len(pairs):
        return dict(any_pair=0., worst_one_pair=0., pairs_above_five_percent=0, pairs=0,
                    worst_reading=None, worst_command=None, cap_for_one_unseen_pair=1.,
                    cap_for_arbitrary_unseen_pairs=1.)
    scenarios = len(pairs) + 1
    batches = np.arange(scenarios)[:, None, None, None]
    state = np.full((scenarios, phase.PHASES, phase.PHASES), 1. / phase.PHASES ** 2)
    operators = []
    for pair, unfamiliar, destination in modes:
        surviving = np.concatenate((~unfamiliar[None], pair[None] != pairs[:, None, None, None]))
        operators.append((surviving, destination[None]))
    for age in range(phase.TURNS):
        reveal = phase.PULSE if age else 1.
        arrivals = np.zeros_like(state)
        for (surviving, destination), chance in zip(operators, (reveal, 1. - reveal), strict=True):
            mass = state[:, :, :, None] * surviving * (chance / len(phase.TICKS))
            np.add.at(arrivals, (batches, destination, engineering.GOAL[None]), mass)
        state = (1. - phase.GOAL_REFRESH) * arrivals + phase.GOAL_REFRESH * arrivals.mean(axis=2, keepdims=True)
    probabilities = 1. - state.sum(axis=(1, 2))
    one = probabilities[1:]
    worst = int(np.argmax(one))
    reading, command = divmod(int(pairs[worst]), len(engineering.MOVES))
    if not 0. <= one[worst] <= probabilities[0] + 1.e-12 <= 1. + 1.e-12:
        raise ValueError('the combined failure boundary must contain every individual pair')
    return dict(any_pair=float(probabilities[0]), worst_one_pair=float(one[worst]),
                worst_reading=reading, worst_command=engineering.MOVES[command],
                pairs_above_five_percent=int(np.count_nonzero(one > .05)), pairs=len(pairs),
                cap_for_one_unseen_pair=min(1., .05 / max(float(one[worst]), .05)),
                cap_for_arbitrary_unseen_pairs=min(1., .05 / max(float(probabilities[0]), .05)))


def solve():
    case = engineering.fitted_engineering_case()
    return {name: first_visit(branches(case['policy'], case['known'], case['observed_pairs'], raw_guard=raw_guard))
            for name, raw_guard in (('raw_guard', True), ('state_guard', False))}


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    write_json(args.output, solve())
