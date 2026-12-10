"""Apply decision separation to the original offline transfer and shifted worlds."""

import argparse
from itertools import combinations, count, product
from math import ceil, comb, log, log1p, sqrt
from pathlib import Path

import numpy as np
from scipy.stats import binom

from confirmatory.study import write_csv
from frontier import HORIZONS, RATES, SAFE_RETENTION, SHIFT_RADIUS, SOURCE_RETENTION, TASKS, evaluate, gain
from wide_transfer.decision_separation import (Alternatives, common_frontier, fixed_schedule_frontier,
                                               joint_separation, pair_separation)
from wide_transfer.protected_decision_frontier import Probe, solve


CHANGED_ACTIONS = (0, 1, 2)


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


def bank(horizon):
    return [(0, 0, 0.), *product(range(len(SOURCE_RETENTION)), range(1, horizon + 1), RATES)]


def compare(task, horizon, fixed_budget):
    policy_bank = bank(horizon)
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


def single_shift_alternatives(task, horizon):
    """Keep source observations fixed and allow one of three target actions to shift."""
    policies = bank(horizon)
    baseline = evaluate(task, horizon, 0, 0., SAFE_RETENTION).return_
    gains = np.asarray([[gain(evaluate(task, horizon, prefix, rate,
                                      SOURCE_RETENTION[action] - SHIFT_RADIUS * (action == changed)).return_, baseline)
                         for action, prefix, rate in policies] for changed in CHANGED_ACTIONS])
    exposure = np.broadcast_to([rate > 0 for _, _, rate in policies], gains.shape)
    return Alternatives(gains, gains < 0., exposure, gains.max(axis=1))


def joint_comparison(alternatives, task, horizon):
    gains, harm, exposure, oracle = alternatives.gain, alternatives.harm, alternatives.exposure, alternatives.oracle_gain
    pairwise = []
    for left, right in combinations(CHANGED_ACTIONS, 2):
        keep = [left, right]
        pair = Alternatives(gains[keep], harm[keep], exposure[keep], oracle[keep])
        pairwise.append(pair_separation(pair, .8))
    separation = joint_separation(alternatives, .8)
    if separation is None or any(value is None for value in pairwise):
        raise ValueError("every world in the single-command shift comparison has a safe oracle")
    common, _ = common_frontier(alternatives)
    return dict(reward=task.reward, recovery=task.recovery, horizon=horizon, candidates=gains.shape[1],
                common_gain_fraction=round(max(0., common), 9), maximum_pair_separation=round(max(pairwise), 9),
                all_worlds_joint_separation=round(separation, 9), all_worlds_information_lower=round(2 * separation**2, 9),
                pairs_with_common_target=sum(value <= 1e-10 for value in pairwise))


def nondominated(alternatives, risk):
    gain, harm, exposed = alternatives.gain, alternatives.harm, alternatives.exposure
    criteria = np.column_stack((gain.T, -harm.T, -(harm - risk * exposed).T))
    entries, unique = np.unique(criteria, axis=0, return_index=True)
    kept = [index for index, row in zip(unique, entries, strict=True)
            if not np.any(np.all(entries >= row, axis=1) & np.any(entries > row, axis=1))]
    return Alternatives(gain[:, kept], harm[:, kept], exposed[:, kept], alternatives.oracle_gain)


def fixed_probe_likelihoods(retention, budget):
    def counts(probability, sample):
        return np.column_stack([comb(sample, n) * probability**n * (1 - probability)**(sample - n)
                                for n in range(sample + 1)])

    for first in range(budget + 1):
        for second in range(budget - first + 1):
            sample = (first, second, budget - first - second)
            likelihood = np.ones((len(CHANGED_ACTIONS), 1))
            for probability, count in zip(retention, sample, strict=True):
                likelihood = (likelihood[:, :, None] * counts(probability, count)[:, None, :]).reshape(len(CHANGED_ACTIONS), -1)
            yield likelihood


def adaptive_comparison(alternatives, row):
    risk = .05
    offers = nondominated(alternatives, risk)
    retention = [[SOURCE_RETENTION[action] - SHIFT_RADIUS * (action == changed) for changed in CHANGED_ACTIONS]
                 for action in CHANGED_ACTIONS]
    probabilities = np.asarray(retention)
    probes = [Probe(1, np.column_stack((probability, 1 - probability))) for probability in probabilities]
    for budget in range(9):
        fixed = fixed_schedule_frontier(offers, fixed_probe_likelihoods(probabilities, budget), risk)
        adaptive = solve(offers, probes, budget, risk)
        if fixed > adaptive.oracle_fraction + 1e-8 or adaptive.total_harm.max() > risk + 1e-8:
            raise ValueError("the adaptive comparison failed its fixed-schedule or harm check")
        yield dict(reward=row['reward'], recovery=row['recovery'], horizon=row['horizon'], probes=budget,
                   candidates=row['candidates'], undominated_candidates=offers.gain.shape[1],
                   adaptive_frontier=round(adaptive.oracle_fraction, 9), fixed_frontier=round(fixed, 9),
                   adaptive_maximum_harm=round(float(adaptive.total_harm.max()), 9),
                   adaptive_mean_probe_cost=round(float(adaptive.expected_probe_cost.mean()), 6))


def joint_report(output, adaptive_output):
    rows, budgets = [], []
    for task, horizon in product(TASKS, HORIZONS):
        alternatives = single_shift_alternatives(task, horizon)
        comparison = joint_comparison(alternatives, task, horizon)
        rows.append(comparison)
        if adaptive_output is not None and comparison['pairs_with_common_target'] == 3 and comparison['common_gain_fraction'] < .8:
            budgets.extend(adaptive_comparison(alternatives, comparison))
    for path, records in ((output, rows), (adaptive_output, budgets)):
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            write_csv(path, records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--joint-output", type=Path)
    parser.add_argument("--adaptive-output", type=Path)
    options = parser.parse_args()
    report(options.output)
    if options.joint_output is not None or options.adaptive_output is not None:
        joint_report(options.joint_output, options.adaptive_output)
