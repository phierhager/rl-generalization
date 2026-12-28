"""Calibrate decision-level risk on other disclosed irreversible families."""

import argparse
from collections import defaultdict
from csv import DictReader
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

from confirmatory.study import write_csv


HARM_LIMIT = .05
ADVANTAGE_FLOOR = .0375
METHODS = 'constant', 'coverage', 'fold_disagreement', 'directional_ratio'


def read(files):
    grouped, seen = defaultdict(list), set()
    for path in files:
        with path.open(encoding='utf-8', newline='') as file:
            for row in DictReader(file):
                case = tuple(row[key] for key in ('family', 'law', 'draw', 'profile', 'option'))
                if case in seen:
                    raise ValueError('repeat candidate directions would leak outcomes between calibration cells')
                seen.add(case)
                decision = float(row['decision'])
                if decision > 0.:
                    grouped[row['family']].append((float(row['realized']) < 0., 0., -float(row['support']),
                                                   float(row['fold_disagreement']),
                                                   float(row['radius']) / max(ADVANTAGE_FLOOR, decision)))
    return {family: np.asarray(cells, dtype=float) for family, cells in grouped.items()}


def predictions(score, harms, test):
    center, scale = score.mean(), score.std()
    intercept = float(logit(np.clip(harms.mean(), .0001, .9999)))
    if scale == 0.:
        return np.full_like(test, expit(intercept))
    fit = (score - center) / scale

    def loss(parameters):
        baseline, slope = parameters
        logodds = baseline + slope*fit
        return float((np.logaddexp(0, logodds) - harms*logodds).mean() + .005*slope**2)

    result = minimize(loss, (intercept, 0.), bounds=[(None, None), (0., None)])
    if not result.success:
        raise ValueError('calibration failed on the independent reference families')
    baseline, slope = result.x
    return expit(baseline + slope*(test - center)/scale)


def analyze(grouped):
    if len(grouped) < 2:
        raise ValueError('leave-one-family-out calibration needs multiple families')
    for family, held in sorted(grouped.items()):
        source = np.concatenate([cells for name, cells in grouped.items() if name != family])
        observed = held[:, 0]
        for index, method in enumerate(METHODS, start=1):
            predicted = predictions(source[:, index], source[:, 0], held[:, index])
            positive, negative = predicted[observed == 1.], predicted[observed == 0.]
            ordering = positive[:, None] - negative
            offered = predicted <= HARM_LIMIT
            yield dict(family=family, method=method, tested=len(observed), predicted=float(predicted.mean()),
                       observed=float(observed.mean()), brier=float(np.mean((observed - predicted)**2)),
                       auc=float(np.mean((ordering > 0.) + .5*(ordering == 0.))) if ordering.size else None,
                       offers=int(offered.sum()), lower_payoff_offers=int(observed[offered].sum()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True, nargs='+')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    write_csv(args.output, list(analyze(read(args.input))))
