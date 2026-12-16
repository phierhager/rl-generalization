"""Stop collecting protected evidence in modes whose directional risk is resolved."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np

from confirmatory.study import write_csv
from wide_transfer.first_change_evidence_cost import ALPHA, COUNTS, FULL_COST, READ_COST, critical_count, exposure_lower
from wide_transfer.first_change_safe_frontier import HARM_CAP


LOOKS = (*COUNTS, 12288, 16384)
BUDGETS = 131072, 262144, 524288, 1048576, 2097152
REPLICATIONS, SEED = 4096, 2286500
FIXTURES = {
    'unequal_difficulty': ((.42, .005), (.37, .02)),
    'reversed_difficulty': ((.37, .02), (.42, .005)),
    'equal_difficulty': ((.40, .014), (.40, .014)),
    'unsafe_alternative': ((.42, .005), (.37, .08)),
}
FAVORABLE_GAIN = .82


def sample(mode, rng, unknown, tail):
    exposure, risk = mode
    previous, count, losses = 0, np.zeros(REPLICATIONS, dtype=int), np.zeros(REPLICATIONS, dtype=int)
    charges, certificates = [], []
    for total in LOOKS:
        newly_exposed = rng.binomial(total - previous, exposure, size=REPLICATIONS)
        losses += rng.binomial(newly_exposed, risk)
        count += newly_exposed
        previous = total
        joint_cap = critical_count(total, (HARM_CAP - unknown) / (1 - unknown), tail)
        observed_ratio = exposure_lower(total, tail)[count]
        maximum_risk = np.full(REPLICATIONS, -1.)
        exposed = count > 0
        maximum_risk[exposed] = HARM_CAP - unknown * (1 - HARM_CAP) / ((1 - unknown) * observed_ratio[exposed])
        conditional_cap = critical_count(count, maximum_risk, tail)
        certificates.append(exposed & (losses <= np.minimum(joint_cap, conditional_cap)))
        charges.append(READ_COST * total + (FULL_COST - READ_COST) * count.copy())
    return np.asarray(charges), np.asarray(certificates)


def elapsed(modes):
    charges, passed = (np.asarray(items) for items in zip(*modes, strict=True))
    found = passed.any(axis=1).all(axis=0)
    first = passed.argmax(axis=1)
    mode = np.arange(len(modes))[:, None]
    histories = np.arange(REPLICATIONS)[None, :]
    stop_time = charges[mode, first, histories].sum(axis=0).astype(float)
    balanced_time = charges[mode, first.max(axis=0)[None, :], histories].sum(axis=0).astype(float)
    stop_time[~found] = balanced_time[~found] = np.inf
    if np.any(stop_time > balanced_time):
        raise ValueError('a resolved mode cannot improve the cost of a frozen passed certificate')
    return {'equal_rounds': balanced_time, 'stop_resolved_modes': stop_time}


def table():
    for index, (name, modes) in enumerate(FIXTURES.items()):
        tail = ALPHA / (3 * len(modes) * len(LOOKS))
        for unknown in (0., .005):
            rng = np.random.default_rng(SEED+index)
            times = elapsed([sample(mode, rng, unknown, tail) for mode in modes])
            for (method, needed), budget in product(times.items(), BUDGETS):
                released = needed <= budget
                earned = np.maximum(0., 1. - needed / budget) * FAVORABLE_GAIN
                yield dict(fixture=name, rule=method, unknown_mass=unknown, deadline=budget, repetitions=REPLICATIONS,
                           released=int(released.sum()), mean_final_gain=float(released.mean() * FAVORABLE_GAIN),
                           mean_cumulative_gain=float(earned.mean()),
                           median_paid_in_releases=float(np.median(needed[released])) if released.any() else None)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    write_csv(args.output, list(table()))
