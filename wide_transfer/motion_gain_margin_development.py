"""Test a disagreement-scaled gain margin across disclosed motion mechanisms."""

import argparse
from collections import defaultdict
from itertools import product
from pathlib import Path

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import motion_selection_development as experiment


DRAWS = range(2099400, 2099408)
SCALE_FLOOR = .05


def points():
    development, test = defaultdict(list), defaultdict(list)
    for cohort, groups in (('development', development), ('assessment', test)):
        for case in product(experiment.motion.MODELS, (False, True), DRAWS):
            for stratum, bank in experiment.candidate_banks(cohort, *case, ensemble=True):
                for search in experiment.SEARCH:
                    winner = bank.predictions[:search].argmax()
                    prediction, outcome, best = bank.sampled(search)
                    scale = SCALE_FLOOR + bank.disagreement[winner]
                    groups[*stratum, search].append((prediction, outcome, best, scale))
    return development, test


def score(rows, calibration, scaled):
    estimates, outcomes, best, widths = rows.T
    historical, actual, _, historical_widths = calibration.T
    if not scaled:
        widths = np.ones_like(widths)
        historical_widths = np.ones_like(historical_widths)
    errors = np.sort((historical - actual) / historical_widths)
    tail = len(errors) - np.searchsorted(errors, estimates / widths, side='right')
    risk = (tail + .5) / (len(errors) + 1.)
    released = (risk <= .05) & (estimates > 0.)
    loss = outcomes < -1.e-12
    realized = float(outcomes[released].sum())
    return dict(contexts=len(rows), calibration_contexts=len(calibration), risk_mean=float(risk.mean()),
                harm_mean=float(loss.mean()), brier=float(np.square(risk - loss).mean()),
                deployed=int(released.sum()), harmful=int((released & loss).sum()),
                gain_per_context=realized / len(rows), bank_gain_per_context=float(best.mean()),
                average_width=float(widths.mean()))


def study():
    development, test = points()
    for key, rows in sorted(test.items()):
        family, dynamics, horizon, burst, model, search = key
        matched, pooled = [], []
        for (source, _, duration, schedule, method, size), previous in development.items():
            if source == family or method != model:
                continue
            pooled.extend(previous)
            if (duration, schedule, size) == (horizon, burst, search):
                matched.extend(previous)
        matched = np.asarray(matched)
        candidates = (('absolute_matched', matched, False), ('scaled_matched', matched, True),
                      ('scaled_pooled', np.asarray(pooled), True))
        for rule, calibration, scaled in candidates:
            yield dict(family=family, dynamics_edit=dynamics, horizon=horizon, burst=burst,
                       model=model, search=search, rule=rule, **score(np.asarray(rows), calibration, scaled))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    write_csv(args.output, list(study()))
