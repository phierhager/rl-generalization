"""Allocate protected reviews to uncertain differences between complete programs."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from importlib import import_module
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import irreversible_directional_bank_development as directional
from wide_transfer import irreversible_program_bank_development as model


DRAWS = range(2309890, 2309902)
ARMS = 'uniform_bank_review', 'targeted_bank_review'
BUDGETS = (8, 16, 32)


def assignments(profiles, arity, seed):
    rng = Random(seed)
    fixed = [tuple([index] * profiles) for index in range(arity)]
    cyclic = [tuple((profile + shift) % arity for profile in range(profiles)) for shift in range(arity)]
    random = [tuple(rng.randrange(arity) for _ in range(profiles)) for _ in range(64)]
    return tuple(dict.fromkeys((*fixed, *cyclic, *random)))


class ReturnDesign:
    def __init__(self, feature_table, primary):
        self.feature_table = feature_table
        self.with_intercept = np.concatenate((np.ones((*feature_table.shape[:2], 1)), feature_table), axis=2)
        self.profiles = np.arange(feature_table.shape[0])
        centered = self.with_intercept - self.with_intercept[self.profiles, primary][:, None, :]
        self.directions = centered.reshape(-1, centered.shape[-1])
        precision = np.full(self.with_intercept.shape[-1], model.credit.ridge.PENALTY)
        precision[0] = .001
        self.covariance = np.diag(1. / precision)

    def projected(self, maps):
        return self.with_intercept[self.profiles[None, :], maps].mean(axis=1)

    def choose(self, forecasts):
        updated = forecasts @ self.covariance
        reductions = np.sum((updated @ self.directions.T)**2, axis=1)
        scale = 1. + np.sum(updated * forecasts, axis=1)
        return int(np.argmax(reductions / scale))

    def observe(self, visits):
        profile, program = zip(*visits, strict=True)
        observed = self.with_intercept[np.asarray(profile), np.asarray(program)].mean(axis=0)
        delta = self.covariance @ observed
        self.covariance -= np.outer(delta, delta) / (1. + observed @ delta)

    def variance(self):
        return float(np.sum((self.directions @ self.covariance) * self.directions))


def evaluate(case, panels):
    family, law, draw = case
    credit = model.credit
    panel, seed = import_module(panels[family]), f'engineering-irreversible-review-design:{family}:{law}:{draw}'
    source, initial_charge = credit.protected.probe(panel, family, law, f'{seed}:source',
        credit.Policy(seed=f'{seed}:source-assignment', shared=True), model.SOURCE)
    forecast = model.forecast(credit.programs(source))
    selected = model.choose_bank(forecast)
    bank = tuple(credit.PROGRAMS[index] for index in selected)
    forecast = forecast[:, selected]
    primary = forecast.argmax(axis=1)
    features = model.review_features(bank)
    values = np.asarray([[features[profile, program] for program in bank] for profile in range(credit.PROFILES)])
    lookup = {program: index for index, program in enumerate(bank)}
    pool = assignments(credit.PROFILES, len(bank), f'{seed}:pool')
    uniform = Random(f'{seed}:uniform-review')
    random_maps = [tuple(uniform.randrange(len(bank)) for _ in range(credit.PROFILES)) for _ in range(BUDGETS[-1])]
    floor, span = panel.FAMILIES[family].baseline, panel.ceiling(family, law) - panel.FAMILIES[family].baseline
    rows = []
    for arm in ARMS:
        statistics = ReturnDesign(values, primary)
        starting_variance = statistics.variance()
        expected = statistics.projected(np.asarray(pool))
        recorded, charge, exposures = [], 0, []
        for turn, random_map in enumerate(random_maps, 1):
            chosen = random_map
            if arm == ARMS[1] and turn % 4:
                chosen = pool[statistics.choose(expected)]
            policy = credit.Policy(bank=tuple(bank[index] for index in chosen))
            trials, spent = credit.protected.probe(panel, family, law, f'{seed}:review:{turn}', policy, 1)
            record, = credit.programs(trials)
            statistics.observe(tuple((profile, lookup[program]) for profile, program in record[0]))
            recorded.append(record)
            exposures.append(chosen)
            charge += spent
            if turn in BUDGETS:
                predictions = model.refit(recorded, bank, forecast)
                selected = predictions.argmax(axis=1)
                candidate = credit.Policy(bank=tuple(bank[index] for index in selected))
                assessment, _ = credit.protected.probe(panel, family, law, f'{seed}:assessment:{turn}', candidate, credit.ASSESS)
                rows.append(dict(family=family, law=law, draw=draw, arm=arm, reviews=turn, source_charge=initial_charge,
                                 review_charge=charge, variance_ratio=statistics.variance() / starting_variance,
                                 gain=(mean(paid for _, _, paid in assessment) - floor) / span,
                                 distinct_assignments=len(set(exposures))))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    cases = (*model.credit.order.CASES, *directional.ADDITIONAL_CASES)
    panels = {family: model.credit.panel.__name__ for family, _ in model.credit.order.CASES}
    panels.update({family: directional.additional.__name__ for family, _ in directional.ADDITIONAL_CASES})
    roster = ((family, law, draw) for (family, law), draw in product(cases, DRAWS[:1] if args.smoke else DRAWS))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for group in pool.map(partial(evaluate, panels=panels), roster) for row in group])
