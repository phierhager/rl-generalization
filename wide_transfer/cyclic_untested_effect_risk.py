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


def unseen_pairs(modes):
    return np.unique(np.concatenate([pair[unfamiliar] for pair, unfamiliar, _ in modes]))


def crossing_probabilities(modes, boundaries):
    scenarios = len(boundaries[0])
    batches = np.arange(scenarios)[:, None, None, None]
    state = np.full((scenarios, phase.PHASES, phase.PHASES), 1. / phase.PHASES ** 2)
    operators = [(~blocked, destination[None]) for (_, _, destination), blocked in zip(modes, boundaries, strict=True)]
    for age in range(phase.TURNS):
        reveal = phase.PULSE if age else 1.
        arrivals = np.zeros_like(state)
        for (surviving, destination), chance in zip(operators, (reveal, 1. - reveal), strict=True):
            mass = state[:, :, :, None] * surviving * (chance / len(phase.TICKS))
            np.add.at(arrivals, (batches, destination, engineering.GOAL[None]), mass)
        state = (1. - phase.GOAL_REFRESH) * arrivals + phase.GOAL_REFRESH * arrivals.mean(axis=2, keepdims=True)
    return 1. - state.sum(axis=(1, 2))


def pair_probabilities(modes, pairs):
    return crossing_probabilities(modes, [np.concatenate((unfamiliar[None], pair[None] == pairs[:, None, None, None]))
                                          for pair, unfamiliar, _ in modes])


def first_visit(modes):
    pairs = unseen_pairs(modes)
    if not len(pairs):
        return dict(any_pair=0., worst_one_pair=0., pairs_above_five_percent=0, pairs=0,
                    worst_reading=None, worst_command=None, cap_for_one_unseen_pair=1.,
                    cap_for_arbitrary_unseen_pairs=1.)
    probabilities = pair_probabilities(modes, pairs)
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


def validation_frontier(modes, harm_limit=.05):
    """Price perfect pair checks on a fixed candidate and a known benign path law."""
    pairs = unseen_pairs(modes)
    probabilities = pair_probabilities(modes, pairs)[1:]
    order = np.argsort(-probabilities, kind='stable')
    ranked, probabilities = pairs[order], np.maximum(0., probabilities[order])

    def remaining_risk(checks):
        boundaries = [np.isin(pair, ranked[checks:])[None] for pair, _, _ in modes]
        return float(np.clip(crossing_probabilities(modes, boundaries)[0], 0., 1.))

    limited = []
    for exceptions in (1, 2, 4, 8, 16, 32):
        for checks in range(len(ranked) + 1):
            bound = float(probabilities[checks:checks + exceptions].sum())
            if bound <= harm_limit:
                break
        limited.append(dict(exceptions=exceptions, validated_pairs=checks, harm_upper=bound,
                            harm_if_all_remaining_can_fail=remaining_risk(checks)))

    low, high = 0, len(ranked)
    while low < high:
        midpoint = (low + high) // 2
        if remaining_risk(midpoint) <= harm_limit:
            high = midpoint
        else:
            low = midpoint + 1
    return dict(unseen_pairs=len(ranked), harm_limit=harm_limit, limited_exceptions=limited,
                unrestricted=dict(validated_pairs=low, harm=remaining_risk(low),
                                  harm_with_one_less_check=remaining_risk(low - 1) if low else None))


def solve(*, validation=False):
    case = engineering.fitted_engineering_case()
    assess = validation_frontier if validation else first_visit
    return {name: assess(branches(case['policy'], case['known'], case['observed_pairs'], raw_guard=raw_guard))
            for name, raw_guard in (('raw_guard', True), ('state_guard', False))}


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--validation-frontier', action='store_true')
    args = cli.parse_args()
    write_json(args.output, solve(validation=args.validation_frontier))
