"""Quantify value-relevant ambiguity in two previously disclosed finite tasks."""

import argparse
from collections import defaultdict
from functools import cache
from math import isclose
from pathlib import Path

from confirmatory.study import write_csv
from wide_transfer.panel import FALLBACK, REGIMES
from wide_transfer.typed_panel import FAMILIES, blueprint, oracle


TASKS = ("tiger", "goofspiel")
READOUTS = ("public", "time_only")


def compare(family, regime, channels):
    starting, observe, transition, native_actions = blueprint(family)
    spec = FAMILIES[family]
    actions = (FALLBACK, *native_actions)
    active = regime != "stationary"

    @cache
    def full(state, remaining):
        result = [spec.baseline]
        for action in native_actions:
            branches = transition(state, action, regime, active)
            result.append(sum(weight * (max(full(following, remaining - 1)) if remaining > 1 and reward is None else reward or 0)
                              for weight, following, _, reward in branches))
        return tuple(result)

    @cache
    def visit(belief, remaining):
        known = [(mass, full(state, remaining)) for state, mass in belief]
        expected = tuple(sum(mass * candidates[index] for mass, candidates in known) for index in range(len(actions)))
        best_known = sum(mass * max(candidates) for mass, candidates in known)
        best_common = max(expected)
        index = max(i for i, value in enumerate(expected) if isclose(value, best_common, rel_tol=0, abs_tol=1e-13))
        chosen = actions[index]
        conflict = not any(all(isclose(candidates[i], max(candidates), rel_tol=0, abs_tol=1e-13) for _, candidates in known)
                           for i in range(len(actions)))
        realized, lost, unresolved = 0.0, max(0.0, best_known - expected[index]), float(conflict)
        if chosen == FALLBACK:
            return spec.baseline, lost, unresolved
        groups = defaultdict(lambda: defaultdict(float))
        for state, mass in belief:
            for likelihood, following, observation, reward in transition(state, chosen, regime, active):
                weight = mass * likelihood
                if reward is not None or remaining == 1:
                    realized += weight * (reward or 0.0)
                else:
                    public = observation if channels == "public" else None
                    groups[public][following] += weight
        for probabilities in groups.values():
            rate = sum(probabilities.values())
            updated = tuple(sorted((state, weight / rate) for state, weight in probabilities.items() if weight))
            score, future_lost, future_unresolved = visit(updated, remaining - 1)
            realized += rate * score
            lost += rate * future_lost
            unresolved += rate * future_unresolved
        return realized, lost, unresolved

    initial = defaultdict(list)
    for mass, state in starting:
        signal = observe(state, regime, active) if channels == "public" else None
        initial[signal].append((state, mass))
    native_value = sum(mass * max(full(state, spec.horizon)) for mass, state in starting)
    realized = regret = conflicts = 0.0
    for possibilities in initial.values():
        mass = sum(weight for _, weight in possibilities)
        belief = tuple(sorted((state, weight / mass) for state, weight in possibilities))
        result, lost, conflict = visit(belief, spec.horizon)
        realized += mass * result
        regret += mass * lost
        conflicts += mass * conflict
    if not isclose(native_value - realized, regret, rel_tol=0, abs_tol=1e-10):
        raise ValueError(f"posterior regret did not account for the exact oracle gap in {family}/{regime}/{channels}")
    return dict(family=family, regime=regime, readout=channels, full_value=native_value, policy_value=realized,
                public_optimum=oracle(family, regime)[0] if channels == "public" else None, directional_regret=regret,
                conflicts=conflicts)


def report(family, output):
    rows = [compare(family, mode, readout) for mode in REGIMES for readout in READOUTS]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "analytic-information-gap.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=TASKS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report(args.family, args.output)
