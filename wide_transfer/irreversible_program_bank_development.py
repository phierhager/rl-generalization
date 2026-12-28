"""Use matched terminal returns to select among a small bank of complete programs."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import irreversible_credit_acquisition_development as credit
from wide_transfer.lease_retention_tasks import DRIVE
from wide_transfer.scope_monitor_tasks import SECURE


DRAWS = range(2309780, 2309796)
SOURCE, REVIEW, BANK = 32, 32, 3
ARMS = 'wide_fit', 'frozen_bank_rank', 'measured_bank_rank'


def forecast(records):
    features = credit.BANKS['profile_main_global_pairs']
    design = np.asarray([np.mean([features[item] for item in visits], axis=0) for visits, _ in records])
    weights, bias = credit.ridge.fit_dual(design, np.asarray([paid for _, paid in records]))
    return np.asarray([[float(features[profile, program] @ weights) + bias for program in credit.PROGRAMS]
                       for profile in range(credit.PROFILES)])


def choose_bank(scores, limit=BANK):
    selected = [int(scores.mean(axis=0).argmax())]
    maximum = scores[:, selected[0]]
    for _ in range(limit - 1):
        choices = np.maximum(scores, maximum[:, None]).mean(axis=0)
        choices[selected] = -np.inf
        selected.append(int(choices.argmax()))
        maximum = np.maximum(maximum, scores[:, selected[-1]])
    return selected


class RandomBank(credit.Policy):
    def __init__(self, programs, seed):
        super().__init__(bank=programs)
        self.options, self.random = programs, Random(seed)

    def start(self, reading):
        self.bank = tuple(self.random.choice(self.options) for _ in range(credit.PROFILES))
        return super().start(reading)


def review_features(choices):
    phi = np.eye(credit.PROFILES)
    psi = np.eye(len(choices)) - 1. / len(choices)
    return {(profile, program): np.concatenate((state, action, .5*np.outer(state, action).ravel()))
            for profile, state in enumerate(phi) for program, action in zip(choices, psi, strict=True)}


def review_design(records, choices, predicted, features):
    lookup = {program: index for index, program in enumerate(choices)}
    design, residual = [], []
    for visits, paid in records:
        design.append(np.mean([features[item] for item in visits], axis=0))
        residual.append(paid - mean(predicted[profile, lookup[program]] for profile, program in visits))
    return np.asarray(design), np.asarray(residual)


def refit(records, choices, predicted):
    features = review_features(choices)
    design, residual = review_design(records, choices, predicted, features)
    weights, bias = credit.ridge.fit_dual(design, residual)
    correction = np.asarray([[features[profile, program] @ weights for program in choices]
                             for profile in range(credit.PROFILES)])
    return predicted + bias + correction


def evaluate(item):
    (family, law), draw = item
    panel, seed = credit.panel, f'engineering-irreversible-program-bank:{family}:{law}:{draw}'
    floor, span = panel.FAMILIES[family].baseline, panel.ceiling(family, law) - panel.FAMILIES[family].baseline
    explorer = credit.Policy(seed=f'{seed}:source-choice', shared=True)
    source, source_charge = credit.protected.probe(panel, family, law, f'{seed}:fitting', explorer, SOURCE)
    source = credit.programs(source)
    predicted = forecast(source)
    nominated = choose_bank(predicted)
    offer = tuple(credit.PROGRAMS[index] for index in nominated)
    pooled = credit.Policy(seed=f'{seed}:review-choice', shared=True)
    random = RandomBank(offer, f'{seed}:review-choice')
    wide, wide_charge = credit.protected.probe(panel, family, law, f'{seed}:review', pooled, REVIEW)
    bank, bank_charge = credit.protected.probe(panel, family, law, f'{seed}:review', random, REVIEW)
    if wide_charge != bank_charge:
        raise ValueError('both evidence allocations must spend the same number of interactions')
    predicted_rank = predicted[:, nominated]
    measured_rank = refit(credit.programs(bank), offer, predicted_rank)
    wide_options = forecast(source + credit.programs(wide)).argmax(axis=1)
    policies = (tuple(credit.PROGRAMS[index] for index in wide_options),
                tuple(offer[index] for index in predicted_rank.argmax(axis=1)),
                tuple(offer[index] for index in measured_rank.argmax(axis=1)))
    task = credit.order.disclosed.TASKS[family]
    table = [task.payouts(profile, law) for profile in range(credit.PROFILES)]
    physical = tuple(credit.COMMANDS.index(DRIVE[command == SECURE]) if law == 'actions' and command in DRIVE else index
                     for index, command in enumerate(credit.COMMANDS))
    implemented = [tuple(physical[action] for action in program) for program in offer]
    bank_oracle = mean(max(values[program] for program in implemented) for values in table)
    rows = []
    for arm, policy in zip(ARMS, policies, strict=True):
        evidence, _ = credit.protected.probe(panel, family, law, f'{seed}:assessment', credit.Policy(bank=policy), credit.ASSESS)
        rows.append(dict(family=family, law=law, draw=draw, arm=arm, gain=(mean(paid for _, _, paid in evidence) - floor) / span,
                         source_charge=source_charge, review_charge=bank_charge, bank_oracle=bank_oracle,
                         program_count=len(set(policy))))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    roster = product(credit.order.CASES, DRAWS[:1] if args.smoke else DRAWS)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for group in pool.map(evaluate, roster) for row in group])
