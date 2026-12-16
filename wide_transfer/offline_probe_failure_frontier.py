"""Apply the adaptive probe benchmark to counterfactual retention with paid probe failure."""

import argparse
from itertools import product
from math import isclose
from pathlib import Path

import numpy as np

from confirmatory.study import write_csv
from frontier import SHIFT_RADIUS, SOURCE_RETENTION
from wide_transfer.decision_separation import Alternatives
from wide_transfer.offline_decision_separation import fixed_probe_budget
from wide_transfer.protected_decision_frontier import Probe, solve


BUDGETS = (0, 4, 16, 31, 64)
RESTORATION = (0., .5, .9, .99, 1.)
RISK = .05


def evaluate(budget, restoration, conditional, action):
    # The second world only contributes the release harm constraints.
    worlds = Alternatives([[0., 1.], [0., 0.]], [[0., 0.], [0., 1.]], [[0., 1.], [0., 1.]], [1., 0.])
    retention = np.array([SOURCE_RETENTION[action], SOURCE_RETENTION[action] - SHIFT_RADIUS])
    fail = 1 - retention
    likelihood = np.column_stack((retention, restoration * fail, (1 - restoration) * fail))
    return solve(worlds, (Probe(1, likelihood, frozenset({2})),), budget, risk=RISK, conditional=conditional)


def report(output):
    fixed_budget, action, fixed_power = fixed_probe_budget()
    rows = []
    for budget, restored, conditional in product(BUDGETS, RESTORATION, (False, True)):
        result = evaluate(budget, restored, conditional, action)
        if conditional and result.oracle_fraction != 0:
            raise ValueError("finite mutually supported histories admitted a conditionally harmful release")
        if not conditional and restored == 0 and not isclose(result.oracle_fraction, RISK, abs_tol=1e-8):
            raise ValueError("paid rejection supplied an improvement beyond the root release lottery")
        if not conditional and budget == fixed_budget and restored == 1 and result.oracle_fraction + 1e-8 < fixed_power:
            raise ValueError("the optimal restored audit fell short of its fixed-size likelihood-ratio rule")
        if result.total_harm.max() > RISK + 1e-8:
            raise ValueError("the adaptive probe frontier exceeded the shared harm budget")
        rows.append(dict(probe_action=action, probe_budget=budget, restored_failures=restored,
                         conditional_harm_cap=conditional, gain_fraction=round(result.oracle_fraction, 9),
                         paid_harm_invariant=round(float(result.paid_harm[0]), 9),
                         paid_harm_shifted=round(float(result.paid_harm[1]), 9),
                         total_harm_shifted=round(float(result.total_harm[1]), 9),
                         invariant_probe_cost=round(float(result.expected_probe_cost[0]), 6),
                         shifted_probe_cost=round(float(result.expected_probe_cost[1]), 6)))
    output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(output, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    report(parser.parse_args().output)
