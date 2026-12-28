"""Replay a common substitution policy on a family excluded from count selection."""

import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from confirmatory.study import read_csv, write_csv
from online_split_audit import lower_mean
from wide_transfer.substitution_control import DRAWS, SCHEDULES, mean_lower_signed, originals, panel


def select(rows):
    worlds = sorted({(row["family"], row["regime"]) for row in rows})
    table = {(row["family"], row["regime"], row["schedule"]): row for row in rows}
    available = [name for name in SCHEDULES
                 if all(table[family, law, name]["harm_pass"] == "True" for family, law in worlds)]
    if not available:
        return {}
    margins = np.array([[float(table[family, law, name]["witness_80_margin"]) for name in available]
                        for family, law in worlds])
    displacement = np.array([[float(table[family, law, name]["changed_lower"]) for name in available]
                             for family, law in worlds])
    n, size = margins.shape
    constraints = np.vstack((np.c_[-margins, np.zeros(n)], np.c_[-displacement, np.ones(n)]))
    answer = linprog(np.r_[np.zeros(size), -1.], A_ub=constraints, b_ub=np.zeros(2 * n),
                     A_eq=[np.r_[np.ones(size), 0.]], b_eq=[1.], bounds=(0., 1.), method="highs")
    if answer.status == 2:
        return {}
    if not answer.success:
        raise ValueError(f"could not solve the common calibration frontier: {answer.message}")
    return {name: float(weight) for name, weight in zip(available, answer.x[:-1], strict=True) if weight > 0.}


def assess(data, family, law, weights, tail):
    baseline = panel.FAMILIES[family].baseline
    width = 1 - baseline
    ordered = [data[family, law, name] for name in weights]
    probability = np.array(list(weights.values()))
    released = np.array([[float(rows[draw]["released"]) for draw in DRAWS] for rows in ordered])
    exposure = np.array([[rows[draw]["approved"] == "True" for draw in DRAWS] for rows in ordered])
    changed = np.array([[int(rows[draw]["changed"]) / int(rows[draw]["action_count"]) if int(rows[draw]["action_count"]) else 0.
                         for draw in DRAWS] for rows in ordered])
    harm = np.array([[rows[draw]["paid_harm"] == "True" or
                      int(rows[draw]["training_losses"]) + int(rows[draw]["audit_losses"]) > 0
                      for draw in DRAWS] for rows in ordered])
    reference = np.array([float(data[family, law, "reference"][draw]["payout"]) for draw in DRAWS])
    values = probability @ released
    overrides = probability @ (changed * exposure)
    exp_mass = probability @ exposure
    harmful = probability @ harm
    joint = probability @ (harm & exposure)
    gain_lower = mean_lower_signed(values - baseline - .8 * (reference - baseline), -.8 * width, width, tail)
    displacement_lower = lower_mean(overrides, tail)
    unconditional = 1 - lower_mean(1 - harmful, tail)
    active_lower = lower_mean(exp_mass, tail)
    conditional = min(1., (1 - lower_mean(1 - joint, tail)) / active_lower) if active_lower > 0. else None
    return dict(payout=float(values.mean()), witness=float(reference.mean()), gain_margin=gain_lower,
                displacement=float(overrides.mean()), displacement_lower=displacement_lower,
                harm_upper=unconditional, conditional_upper=conditional,
                gain_pass=gain_lower >= 0., harm_pass=conditional is not None and max(unconditional, conditional) <= .05)


def report(source, cells, output):
    rows = read_csv(cells)
    data = originals(source)
    comparisons = []
    tail = .05 / (5 * 2 * sum(len(panel.regimes(family)) for family in panel.WITNESSES))
    for family in panel.WITNESSES:
        selected = select([row for row in rows if row["family"] != family])
        designs = (("other_families", selected or {"reference": 1.}), ("fixed_quarter", {"fixed_quarter": 1.}))
        for design, weights in designs:
            schedule = ", ".join(f"{name} {weight:.4f}" for name, weight in weights.items())
            for law in panel.regimes(family):
                metrics = assess(data, family, law, weights, tail)
                formatted = {name: f"{value:.9f}" if isinstance(value, float) else value
                             for name, value in metrics.items()}
                comparisons.append(dict(family=family, regime=law, design=design, schedule=schedule, **formatted))
    output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(output, comparisons)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--cells", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    report(**vars(parser.parse_args()))
