"""Offer extra complete programs only when comparisons warrant expanding a bank."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from importlib import import_module
from itertools import product
from pathlib import Path
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import irreversible_program_bank_development as model
from wide_transfer import irreversible_staged_bank_development as staged
from wide_transfer import live_ordinary_readout_credit_external as additional
from wide_transfer.lease_retention_tasks import DRIVE
from wide_transfer.live_ordinary_readout_credit_external_tasks import DICTIONARY, OH_HELL
from wide_transfer.scope_monitor_tasks import SECURE


DRAWS = range(2309840, 2309856)
ADDITIONAL_DRAWS = range(2309860, 2309876)
ADDITIONAL_CASES = ((DICTIONARY, 'stationary'), (DICTIONARY, 'objective'),
                    (OH_HELL, 'stationary'), (OH_HELL, 'actions'))
ARMS = 'fixed_three', 'unrestricted_six', 'directional_margin', 'independent_agreement'


def ranks(tapes, choices, forecast):
    features = model.review_features(choices)
    full_design, observed = model.review_design(tapes, choices, forecast, features)
    midpoint = len(full_design) // 2
    fit0, bias0 = model.credit.ridge.fit_dual(full_design[:midpoint], observed[:midpoint])
    fit1, bias1 = model.credit.ridge.fit_dual(full_design[midpoint:], observed[midpoint:])
    weights, bias = model.credit.ridge.fit_dual(full_design, observed)
    residual = np.concatenate((observed[:midpoint] - full_design[:midpoint] @ fit1 - bias1,
                               observed[midpoint:] - full_design[midpoint:] @ fit0 - bias0))
    test_error = float(np.sqrt(np.mean(residual**2)))
    profiles = np.arange(model.credit.PROFILES)
    array = np.asarray([[features[profile, program] for program in choices] for profile in profiles])
    full = forecast + array @ weights + bias
    incumbent = full[:, :model.BANK].argmax(axis=1)
    change = full - full[profiles, incumbent][:, None]
    directions = array - array[profiles, incumbent][:, None, :]
    flat = directions.reshape(-1, directions.shape[-1])
    centered = full_design - full_design.mean(axis=0)
    penalty = model.credit.ridge.PENALTY
    cross = centered @ flat.T
    solved = np.linalg.solve(centered @ centered.T + penalty*np.eye(len(centered)), cross)
    leverage = np.maximum(0., (np.sum(flat**2, axis=1) - np.sum(cross*solved, axis=0)) / penalty)
    radius = test_error*np.sqrt(leverage.reshape(change.shape))
    agreement = []
    for scores in (forecast + array @ fit0 + bias0, forecast + array @ fit1 + bias1):
        agreement.append(scores - scores[profiles, incumbent][:, None])
    return incumbent, change, radius, np.minimum(*agreement), np.abs(agreement[0] - agreement[1])


def upgrades(incumbent, delta, gate):
    score = np.where(gate, delta, -np.inf)
    score[:, :model.BANK] = -np.inf
    select = score.argmax(axis=1)
    return np.where(score[np.arange(len(select)), select] > 0., select, incumbent)


def evaluate(item, panel_name):
    (family, law), draw = item
    credit = model.credit
    panel = import_module(panel_name)
    seed = f'engineering-irreversible-directional-bank:{family}:{law}:{draw}'
    floor, span = panel.FAMILIES[family].baseline, panel.ceiling(family, law) - panel.FAMILIES[family].baseline
    logger = credit.Policy(seed=f'{seed}:source-command', shared=True)
    source, source_charge = credit.protected.probe(panel, family, law, f'{seed}:source', logger, model.SOURCE)
    forecast = model.forecast(credit.programs(source))
    nominated = model.choose_bank(forecast, staged.SHORTLIST)
    bank = tuple(credit.PROGRAMS[index] for index in nominated)
    estimated = forecast[:, nominated]
    left, left_charge = credit.protected.probe(panel, family, law, f'{seed}:review',
                                               model.RandomBank(bank[:model.BANK], f'{seed}:review-choice'), model.REVIEW)
    right, right_charge = credit.protected.probe(panel, family, law, f'{seed}:review',
                                                 model.RandomBank(bank, f'{seed}:review-choice'), model.REVIEW)
    if left_charge != right_charge:
        raise ValueError('the two review cohorts must spend the same interaction budget')
    fixed = model.refit(credit.programs(left), bank[:model.BANK], estimated[:, :model.BANK]).argmax(axis=1)
    records = credit.programs(right)
    counts = Counter(pair for visits, _ in records for pair in visits)
    incumbent, delta, radius, agreement, disagreement = ranks(records, bank, estimated)
    ranks_by_arm = (fixed, delta.argmax(axis=1), upgrades(incumbent, delta, delta > radius),
                    upgrades(incumbent, delta, agreement > 0.))
    physical = tuple(credit.COMMANDS.index(DRIVE[command == SECURE]) if law == 'actions' and command in DRIVE else index
                     for index, command in enumerate(credit.COMMANDS))
    implemented = [tuple(physical[action] for action in program) for program in bank]
    task = panel.TASKS[family]
    table = np.asarray([[task.payouts(profile, law)[program] for program in implemented]
                        for profile in range(credit.PROFILES)])
    profiles = np.arange(credit.PROFILES)
    true_changes = table - table[profiles, incumbent][:, None]
    candidates = [dict(family=family, law=law, draw=draw, profile=profile, option=option, decision=delta[profile, option],
                       radius=radius[profile, option], minimum_fold_delta=agreement[profile, option],
                       fold_disagreement=disagreement[profile, option], support=counts[profile, bank[option]],
                       reference_support=counts[profile, bank[incumbent[profile]]], realized=true_changes[profile, option])
                  for profile, option in product(range(credit.PROFILES), range(model.BANK, len(bank)))]
    scores = []
    for arm, selected in zip(ARMS, ranks_by_arm, strict=True):
        actor = credit.Policy(bank=tuple(bank[index] for index in selected))
        assessed, _ = credit.protected.probe(panel, family, law, f'{seed}:assessment', actor, credit.ASSESS)
        extended = selected >= model.BANK
        detrimental = true_changes[profiles, selected] < 0.
        scores.append(dict(family=family, law=law, draw=draw, arm=arm, source_charge=source_charge,
                           review_charge=left_charge, gain=(mean(paid for _, _, paid in assessed) - floor) / span,
                           extended_profiles=int(extended.sum()), harmful_extends=int(np.sum(extended & detrimental))))
    return scores, candidates


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--directions', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--additional-disclosed-families', action='store_true')
    args = parser.parse_args()
    if args.additional_disclosed_families:
        cases, draws, panel = ADDITIONAL_CASES, ADDITIONAL_DRAWS, additional
    else:
        cases, draws, panel = model.credit.order.CASES, DRAWS, model.credit.panel
    roster = product(cases, draws[:1] if args.smoke else draws)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(partial(evaluate, panel_name=panel.__name__), roster))
    write_csv(args.output, [row for summaries, _ in results for row in summaries])
    write_csv(args.directions, [row for _, candidates in results for row in candidates])
