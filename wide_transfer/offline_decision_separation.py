"""Apply decision separation to the original offline transfer and shifted worlds."""

import argparse
from itertools import count, product
from math import ceil, log, log1p, sqrt
from pathlib import Path

import numpy as np
from scipy.stats import binom

from confirmatory.study import write_csv
from frontier import HORIZONS, RATES, SAFE_RETENTION, SHIFT_RADIUS, SOURCE_RETENTION, TASKS, evaluate, gain
from wide_transfer.decision_separation import Alternatives, common_frontier, pair_separation


def required_target_samples(separation):
    """Use the most informative Bernoulli observation as an optimistic benchmark."""
    if separation <= 1e-12:
        return 0
    if separation >= 1:
        return None
    affinities = []
    for before in SOURCE_RETENTION:
        after = before - SHIFT_RADIUS
        affinities.append(sqrt(before * after) + sqrt((1 - before) * (1 - after)))
    return ceil(log1p(-separation ** 2) / (2 * log(min(affinities))))


def fixed_probe_budget(target=.8, risk=.05):
    """Find the smallest fixed one-command sample with enough likelihood-ratio power."""
    if not 0 < target < 1 or not 0 < risk < 1:
        raise ValueError("the fixed probe needs a power and harm limit strictly between zero and one")
    for size in count(1):
        for action, before in enumerate(SOURCE_RETENTION):
            after = before - SHIFT_RADIUS
            cutoff = int(binom.isf(risk, size, after))
            shifted_tail = binom.sf(cutoff, size, after)
            boundary_weight = np.clip((risk - shifted_tail) / binom.pmf(cutoff, size, after), 0, 1)
            power = binom.sf(cutoff, size, before) + boundary_weight * binom.pmf(cutoff, size, before)
            if power >= target:
                return size, action, float(power)


def compare(task, horizon, fixed_budget):
    policy_bank = [(0, 0, 0.), *product(range(len(SOURCE_RETENTION)), range(1, horizon + 1), RATES)]
    baseline = evaluate(task, horizon, 0, 0., SAFE_RETENTION).return_
    outcomes = [[evaluate(task, horizon, prefix, rate, SOURCE_RETENTION[action] - shift)
                 for action, prefix, rate in policy_bank] for shift in (0., SHIFT_RADIUS)]
    values = np.asarray([[gain(value.return_, baseline) for value in world] for world in outcomes])
    mass = np.asarray([[value.alternative_mass for value in world] for world in outcomes])
    exposure = np.broadcast_to([rate > 0 for _, _, rate in policy_bank], values.shape)
    oracle = values.max(axis=1)
    system = Alternatives(values, values < 0, exposure, oracle)
    fraction, weights = common_frontier(system)
    separation = pair_separation(system, .8)
    if separation is None:
        raise ValueError("every world in this exact comparison has a safe oracle policy")
    all_shifted_harmful = bool(np.all(values[1, 1:] < 0))
    risk_only = {}
    if all_shifted_harmful:
        # This comparison places only a harm limit on deployment in the shifted world.
        system = Alternatives(np.vstack((values[0], np.zeros_like(values[1]))), values < 0, exposure, [oracle[0], 0.])
        risk_separation = pair_separation(system, .8, conditional=False)
        fixed_samples, probe_command, fixed_power = fixed_budget
        risk_only = dict(history_separation_risk_only_in_shift=risk_separation,
                         target_samples_lower_risk_only_in_shift=required_target_samples(risk_separation),
                         fixed_probe_samples_unconditional=fixed_samples, fixed_probe_command=probe_command,
                         fixed_probe_power=fixed_power)
    return dict(reward=task.reward, recovery=task.recovery, horizon=horizon, candidates=len(policy_bank),
                invariant_oracle_gain=float(oracle[0]), shifted_oracle_gain=float(oracle[1]),
                common_gain_fraction=max(0., fraction), minimum_unsupported_mass=float(min(mass @ weights)),
                history_separation_80=separation, necessary_direct_target_samples=required_target_samples(separation),
                all_shifted_deployments_harmful=all_shifted_harmful, **risk_only)


def report(output):
    fixed_budget = fixed_probe_budget()
    output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(output, [compare(task, horizon, fixed_budget) for task, horizon in product(TASKS, HORIZONS)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    report(parser.parse_args().output)
