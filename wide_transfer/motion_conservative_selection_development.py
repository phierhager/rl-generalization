"""Evaluate ranking by conservative gain before calibrating the selected policy."""

import argparse
from collections import defaultdict
from itertools import product
from pathlib import Path

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import motion_gain_margin_development as margins
from wide_transfer import motion_selection_development as experiment


RANK_DRAWS = range(2099500, 2099508)
CALIBRATION_DRAWS = range(2099510, 2099518)
ASSESSMENT_DRAWS = range(2099520, 2099528)


def gather(cohort, draws):
    groups = defaultdict(list)
    for case in product(experiment.motion.MODELS, (False, True), draws):
        for stratum, bank in experiment.candidate_banks(cohort, *case, ensemble=True):
            groups[stratum].append(bank)
    return groups


def ranking_penalty(banks):
    residuals = np.concatenate([(bank.predictions - bank.outcomes) / (margins.SCALE_FLOOR + bank.disagreement)
                                for bank in banks])
    return max(0., float(np.quantile(residuals, .95, method='higher')))


def select(banks, search, penalty):
    rows = []
    for bank in banks:
        widths = margins.SCALE_FLOOR + bank.disagreement[:search]
        predictions = bank.predictions[:search]
        actual = bank.outcomes[:search]
        choice = (predictions - penalty * widths).argmax()
        rows.append((predictions[choice], actual[choice], max(0., actual.max()), widths[choice]))
    return rows


def study():
    ranking = gather('ranking', RANK_DRAWS)
    calibration = gather('calibration', CALIBRATION_DRAWS)
    assessment = gather('assessment', ASSESSMENT_DRAWS)
    for (family, model) in product(experiment.motion.MODELS, experiment.MODELS):
        learning = [bank for (source, _, _, _, method), banks in ranking.items()
                    if source != family and method == model for bank in banks]
        independent = [bank for (source, _, _, _, method), banks in calibration.items()
                       if source != family and method == model for bank in banks]
        penalty = ranking_penalty(learning)
        for name, rank in (('nominal', 0.), ('conservative', penalty)):
            calibration_results = np.asarray([row for search in experiment.SEARCH
                                              for row in select(independent, search, rank)])
            for (target, dynamics, horizon, burst, method), banks in assessment.items():
                if target != family or method != model:
                    continue
                for search in experiment.SEARCH:
                    rows = np.asarray(select(banks, search, rank))
                    yield dict(family=family, dynamics_edit=dynamics, model=model, horizon=horizon,
                               burst=burst, search=search, rule=name, ranking_penalty=rank,
                               **margins.score(rows, calibration_results, scaled=True))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    write_csv(args.output, list(study()))
