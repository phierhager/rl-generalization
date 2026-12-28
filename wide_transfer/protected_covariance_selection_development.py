"""Use six protected returns to choose between two fixed terminal-credit estimates."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from importlib import import_module
from pathlib import Path
from random import Random
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer import predictable_terminal_credit_development as credit
from wide_transfer.first_disagreement_comparison import protected


NAMESPACE = 'engineering-protected-credit-covariance-selection'
DRAWS = range(2306060, 2306076)
BUDGETS = 24, 48
SCREEN = 6
MARGIN = .035


def screen(trials, offers, seed):
    choices = [0, 1] * (SCREEN // 2)
    Random(seed).shuffle(choices)
    actors = tuple(credit.ordinary.credit.DeadlineController(offer) for offer in offers)
    samples = [], []
    for chosen in choices:
        measured = trials.sample(actors[chosen], 'matched_covariance_selection')
        if measured is None:
            raise ValueError('each covariance offer needs its three complete comparison episodes')
        samples[chosen].append(measured[1])
    return tuple(mean(values) for values in samples)


def evaluate(case):
    module, family, law, draw = case
    panel = import_module(module)
    seed = f'{NAMESPACE}:{family}:{draw}'
    (histories, commands, fallback, horizon, _, lengths), _ = credit.ordinary.credit.protected_scout(
        panel, (family, law, draw), seed, count=max(BUDGETS), with_witness=False)
    floor, ceiling = panel.FAMILIES[family].baseline, panel.ceiling(family, law)
    width = ceiling - floor
    for count in BUDGETS:
        offers, features = credit.policies(histories[:count], commands, horizon, fallback)
        measured, spent = protected(panel, family, law, f'{seed}:screen', SCREEN,
                                    lambda trials, _: screen(trials, offers, f'{seed}:order'))
        switched = measured[1] - measured[0] >= MARGIN * (1. - floor)
        assessed = []
        for offer in offers:
            (paid,), cost = credit.ordinary.gather(panel, family, law, f'{seed}:assessment', (offer,), credit.ordinary.credit.ASSESS,
                                                    'covariance_selection_fresh_assessment')
            assessed.append((paid, cost))
        point = [(mean(values) - floor) / width for values, _ in assessed]
        yield dict(family=family, law=law, draw=draw, fit_resets=count, features=features,
                   selected_conditional=switched, screen_lift=(measured[1] - measured[0]) / width,
                   trajectory_gain=point[0], conditional_gain=point[1], selected_gain=point[switched],
                   oracle_choice_gain=max(point), fitting_charge=sum(lengths[:count]), screen_charge=spent,
                   assessment_charge=sum(cost for _, cost in assessed), raw_loss=any(min(values) < floor for values, _ in assessed))


def run(case):
    return list(evaluate(case))


def cases():
    designs = tuple({(module, family, law): None for module, family, law, _ in credit.cases()})
    for module, family, law in designs:
        for draw in DRAWS:
            yield module, family, law, draw


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for group in pool.map(run, cases()) for row in group])
