"""Shortlist complete programs with fresh evidence before committing the final review budget."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import irreversible_program_bank_development as model
from wide_transfer.lease_retention_tasks import DRIVE
from wide_transfer.scope_monitor_tasks import SECURE


DRAWS = range(2309800, 2309816)
SHORTLIST, WAVES = 6, (16, 16)
ARMS = 'fixed_three', 'keep_six', 'review_six_then_three'


def evaluate(item):
    (family, law), draw = item
    credit = model.credit
    panel, seed = credit.panel, f'engineering-irreversible-staged-bank:{family}:{law}:{draw}'
    floor, span = panel.FAMILIES[family].baseline, panel.ceiling(family, law) - panel.FAMILIES[family].baseline
    scout = credit.Policy(seed=f'{seed}:source-assignment', shared=True)
    source, source_charge = credit.protected.probe(panel, family, law, f'{seed}:source', scout, model.SOURCE)
    forecast = model.forecast(credit.programs(source))
    candidates = model.choose_bank(forecast, SHORTLIST)
    programs = tuple(credit.PROGRAMS[index] for index in candidates)
    predicted = forecast[:, candidates]
    local_three = tuple(range(model.BANK))
    all_six = tuple(range(SHORTLIST))

    def evidence(indices, wave):
        bank = tuple(programs[index] for index in indices)
        logger = model.RandomBank(bank, f'{seed}:assignment:{wave}')
        outcomes, charge = credit.protected.probe(panel, family, law, f'{seed}:review:{wave}', logger, WAVES[wave])
        return credit.programs(outcomes), charge

    first_three, first_three_charge = evidence(local_three, 0)
    first_six, first_six_charge = evidence(all_six, 0)
    retained = tuple(model.choose_bank(model.refit(first_six, programs, predicted)))
    second_three, second_three_charge = evidence(local_three, 1)
    second_six, second_six_charge = evidence(all_six, 1)
    second_retained, second_retained_charge = evidence(retained, 1)
    if first_three_charge != first_six_charge or len({second_three_charge, second_six_charge, second_retained_charge}) != 1:
        raise ValueError('the evidence schedules must spend the same interaction budget')
    variants = ((local_three, local_three, first_three + second_three),
                (all_six, all_six, first_six + second_six),
                (retained, all_six, first_six + second_retained))
    physical = tuple(credit.COMMANDS.index(DRIVE[command == SECURE]) if law == 'actions' and command in DRIVE else index
                     for index, command in enumerate(credit.COMMANDS))
    task = credit.order.disclosed.TASKS[family]
    table = [task.payouts(profile, law) for profile in range(credit.PROFILES)]
    rows = []
    for arm, (offered, fitted, records) in zip(ARMS, variants, strict=True):
        fitting_choices = tuple(programs[index] for index in fitted)
        inferred = model.refit(records, fitting_choices, predicted[:, fitted])
        indices = [fitted.index(index) for index in offered]
        ordered = inferred[:, indices].argmax(axis=1)
        bank = tuple(programs[index] for index in offered)
        selected = tuple(bank[index] for index in ordered)
        assessed, _ = credit.protected.probe(panel, family, law, f'{seed}:assessment', credit.Policy(bank=selected), credit.ASSESS)
        realized = [tuple(physical[action] for action in program) for program in bank]
        rows.append(dict(family=family, law=law, draw=draw, arm=arm,
                         gain=(mean(payout for _, _, payout in assessed) - floor) / span,
                         bank_oracle=mean(max(returns[program] for program in realized) for returns in table),
                         source_charge=source_charge, review_charge=first_six_charge + second_six_charge,
                         program_count=len(set(selected)), original_nominees_retained=len(set(offered) & set(local_three))))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    roster = product(model.credit.order.CASES, DRAWS[:1] if args.smoke else DRAWS)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for results in pool.map(evaluate, roster) for row in results])
