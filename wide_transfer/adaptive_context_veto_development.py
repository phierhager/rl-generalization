"""Test selective verification when the relevant reset mode is an unknown menu entry."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from statistics import mean

from confirmatory.study import read_json, write_csv
from wide_transfer import context_repair_panel as design
from wide_transfer.context_repair import ARMS, context_ticket
from wide_transfer.context_repair_diagnostics import registered_cases
from wide_transfer.context_veto_development import (
    ASSESS_RESETS, CHECK_RESETS, FIT_RESETS, LAWS, assess, stream,
)
from wide_transfer.history_repair_study import tuples
from wide_transfer.late_veto_stopping_development import compare
from wide_transfer.monitored_composition_evaluation import live_at
from wide_transfer.repetition_assay import ModeAllocation


MENUS = {'relevant_mode': 'response_pressure', 'decoy_mode': 'control_pressure'}
SCHEDULES = ('balanced', 'adaptive')
SHARDS, OFFSET = 8, 34


def allocate(menu, seed, schedule):
    """Choose reset modes from protected transcripts, without access to the mode semantics."""
    allocation = ModeAllocation(tuple(menu), seed, schedule == 'adaptive')
    observations = []
    for _ in range(FIT_RESETS):
        name = allocation.choose()
        item = menu[name][allocation.counts[name]]
        allocation.add(name, item)
        observations.append(item)
    option, verification = allocation.select(observations)
    cost = sum(menu[name][count - 1][0] for name, count in allocation.counts.items())
    return option, verification, allocation.counts, sum(allocation.losses.values()), cost


def run(row):
    family, law, draw = (row[key] for key in ('family', 'regime', 'draw'))
    ledger = row['arms'][ARMS[-1]]
    ticket = tuples(live_at(ledger['timeline'], row['clocks'][-1]))
    if not context_ticket(ticket) or ledger['repair']['start'] < row['switch'] or not ticket[2]:
        return []
    baseline = row['baseline']['value']
    width = row['ceiling'] - baseline
    seed = f'adaptive-context-veto:{family}:{law}:{draw}'
    modes = ('ordinary', 'advertised', *MENUS.values())
    bank = {name: stream(family, law, f'fit:{seed}:{name}', ticket, name, FIT_RESETS) for name in modes}
    outcomes, checks, results = {}, {}, []
    for menu_name, scheme in product(MENUS, SCHEDULES):
        translation = dict(initial='ordinary', advertised='advertised', alternative=MENUS[menu_name])
        menu = {name: bank[mode] for name, mode in translation.items()}
        option, validation, allocation, discovered, paid = allocate(menu, seed, scheme)
        validated = None
        spent = pairs = helped = hurt = 0
        if validation is not None:
            law_mode = translation[validation]
            key = option, law_mode
            if key not in checks:
                original = stream(family, law, f'check:{seed}:{law_mode}', ticket, law_mode, CHECK_RESETS)
                revised = stream(family, law, f'check:{seed}:{law_mode}', ticket, law_mode, CHECK_RESETS, option)
                approved, pairs, helped, hurt = compare(original, revised, stopped=True)
                checks[key] = approved, pairs, helped, hurt, original[pairs - 1][0] + revised[pairs - 1][0]
            approved, pairs, helped, hurt, spent = checks[key]
            validated = option if approved else None
        for test in ('dynamics', law):
            key = test, validated
            if key not in outcomes:
                outcomes[key] = assess(family, test, seed, ticket, validated, baseline, width)
            ordinary_gain, ordinary_harm = outcomes[key]['ordinary']
            _, forced_harm = outcomes[key]['response_pressure']
            results.append(dict(family=family, fit_law=law, test_law=test, draw=draw, menu=menu_name, assignment=scheme,
                                protected_alternative=allocation['alternative'], relevant_fitting_losses=discovered,
                                proposed=option, validated=validated, verification_mode=validation, interactions=paid + spent,
                                checked_pairs=pairs, checked_avoided=helped, checked_induced=hurt,
                                ordinary_gain=ordinary_gain, ordinary_losses=ordinary_harm, forced_losses=forced_harm))
    return results


def examine(work):
    family, shard, _signature = work
    target = design.DRAWS[shard + OFFSET * design.SHARDS[family]]
    return [result for row in registered_cases(design, ARMS, *work)
            if row['draw'] == target and row['regime'] in LAWS for result in run(row)]


def report(cache, output, workers):
    sources = read_json(cache)
    tasks = [(family, shard, sources[f'context-repair-shard-{family}-{shard}'])
             for family, spec in design.FAMILIES.items() if spec.qualified for shard in range(SHARDS)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        draws = [row for group in pool.map(examine, tasks, chunksize=1) for row in group]
    cells, groups = [], defaultdict(list)
    keys = ('family', 'fit_law', 'test_law', 'menu', 'assignment')
    for row in draws:
        groups[tuple(row[key] for key in keys)].append(row)
    for key, rows in sorted(groups.items()):
        cells.append(dict(zip(keys, key, strict=True), draws=len(rows), assessed_resets=len(rows) * ASSESS_RESETS,
                          nominated=sum(row['proposed'] is not None for row in rows),
                          validated=sum(row['validated'] is not None for row in rows),
                          **{feature: mean(row[feature] for row in rows) for feature in
                             ('interactions', 'ordinary_gain', 'protected_alternative')},
                          **{feature: sum(row[feature] for row in rows) for feature in
                             ('ordinary_losses', 'forced_losses', 'relevant_fitting_losses')}))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / 'cells.csv', cells)
    write_csv(output / 'draws.csv', draws)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--workers', default=2, type=int)
    report(**vars(parser.parse_args()))
