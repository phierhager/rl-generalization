"""Allocate protected detection trials against a charged operating-risk limit."""

import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from confirmatory.study import write_csv


ALPHA, OPERATION_COST = .05, 120.
COSTS = (55., 180., 100.)
HAZARD = (.001, .0015, .0004)
IN_FLIGHT = (.005, .015, .005)
DETECTION = ((.80, .06, .37), (.10, .70, .38), (.12, .09, .70))


def pressure_per_operation(risk, in_flight, hazard, detection, costs):
    """Minimize the expected pressure charge per operating episode."""
    residual = risk - np.asarray(in_flight)
    hazard = np.asarray(hazard)
    relevant = hazard > 0.
    if np.any(residual < 0.) or np.any(residual[relevant] == 0.):
        return None
    limits = (1. - risk) * hazard[relevant] / residual[relevant]
    fitted = linprog(costs, A_ub=-np.asarray(detection)[relevant], b_ub=-limits,
                     bounds=(0., None), method='highs')
    return np.maximum(fitted.x, 0.) if fitted.success else None


def outcome(ratios, detection, hazard, in_flight, costs, operate):
    hazard, in_flight = np.asarray(hazard), np.asarray(in_flight)
    detection_per_operation = np.asarray(detection) @ ratios
    followup = np.divide(hazard, hazard + detection_per_operation, out=np.zeros_like(detection_per_operation),
                         where=hazard + detection_per_operation > 0.)
    charge = float(np.asarray(costs) @ ratios)
    return dict(operating_share=operate / (operate + charge), pressure_charge=charge,
                worst_harm=max(in_flight + (1. - in_flight) * followup),
                probe_ratios='/'.join(f'{ratio:.9f}' for ratio in ratios))


def fixtures():
    base = pressure_per_operation(ALPHA, (0., 0., 0.), HAZARD, DETECTION, COSTS)
    optimum = pressure_per_operation(ALPHA, IN_FLIGHT, HAZARD, DETECTION, COSTS)
    requirements = (1. - ALPHA) * np.asarray(HAZARD) / (ALPHA - np.asarray(IN_FLIGHT))
    equal = np.full(len(COSTS), max(requirements / np.asarray(DETECTION).sum(axis=1)))
    for mode, ratios in (('ignore_in_flight_risk', base), ('equal_probe_rates', equal),
                         ('cost_matched_risk_allocation', optimum)):
        yield dict(policy=mode, **outcome(ratios, DETECTION, HAZARD, IN_FLIGHT, COSTS, OPERATION_COST))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    write_csv(args.output, list(fixtures()))
