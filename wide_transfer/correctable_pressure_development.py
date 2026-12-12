"""Compare nominations by observed harm and by harm that a veto can prevent."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean

from confirmatory.study import read_json, write_csv
from wide_transfer import context_repair_panel as design
from wide_transfer.adaptive_context_veto_development import MENUS, allocate
from wide_transfer.context_repair import ARMS, context_ticket
from wide_transfer.context_repair_diagnostics import registered_cases
from wide_transfer.context_veto_development import ASSESS_RESETS, CHECK_RESETS, FIT_RESETS, LAWS, assess, stream
from wide_transfer.history_repair_study import tuples
from wide_transfer.late_veto_stopping_development import compare
from wide_transfer.monitored_composition_evaluation import live_at


PILOT_PAIRS, SHARDS, OFFSET = 6, 8, 35


def select_mode(family, law, ticket, veto, modes, raw_mode, seed):
    effects, cost = {}, 0
    for label, mode in modes.items():
        original = stream(family, law, f'pilot:{seed}:{mode}', ticket, mode, PILOT_PAIRS)
        revised = stream(family, law, f'pilot:{seed}:{mode}', ticket, mode, PILOT_PAIRS, veto)
        effects[label] = sum(int(left[-1]) - int(right[-1]) for left, right in zip(original, revised, strict=True))
        cost += original[-1][0] + revised[-1][0]
    choice = max(modes, key=lambda label: (effects[label], label == raw_mode))
    return choice, effects[choice], cost


def confirmation(family, law, ticket, veto, mode, seed, maximum):
    original = stream(family, law, f'confirm:{seed}:{mode}', ticket, mode, maximum)
    revised = stream(family, law, f'confirm:{seed}:{mode}', ticket, mode, maximum, veto)
    confirmed, pairs, helped, hurt = compare(original, revised, stopped=True)
    spent = original[pairs - 1][0] + revised[pairs - 1][0]
    return veto if confirmed else None, pairs, helped, hurt, spent


def evaluate(row):
    family, law, draw = (row[key] for key in ('family', 'regime', 'draw'))
    ledger = row['arms'][ARMS[-1]]
    ticket = tuples(live_at(ledger['timeline'], row['clocks'][-1]))
    if not context_ticket(ticket) or ledger['repair']['start'] < row['switch'] or not ticket[2]:
        return []
    seed = f'correctable-pressure:{family}:{law}:{draw}'
    floor = row['baseline']['value']
    width = row['ceiling'] - floor
    mode_names = ('ordinary', 'advertised', *MENUS.values())
    streams = {mode: stream(family, law, f'fit:{seed}:{mode}', ticket, mode, FIT_RESETS) for mode in mode_names}
    outcomes, results = {}, []
    for menu, extra in MENUS.items():
        modes = dict(ordinary='ordinary', advertised='advertised', alternate=extra)
        masked = {label: streams[mode] for label, mode in modes.items()}
        candidate, raw_mode, _counts, observed, fit_cost = allocate(masked, seed, 'balanced')
        for method in ('fitting_losses', 'paired_pilot'):
            mode = raw_mode
            approved = None
            pilot_cost = pilot_effects = pairs = helped = hurt = check_cost = 0
            if candidate is not None:
                maximum = CHECK_RESETS
                if method == 'paired_pilot':
                    mode, pilot_effects, pilot_cost = select_mode(family, law, ticket, candidate, modes, raw_mode, seed)
                    maximum -= len(modes) * PILOT_PAIRS
                approved, pairs, helped, hurt, check_cost = confirmation(
                    family, law, ticket, candidate, modes[mode], seed, maximum)
            for test in ('dynamics', law):
                key = approved, test
                if key not in outcomes:
                    outcomes[key] = assess(family, test, seed, ticket, approved, floor, width)
                gain, harm = outcomes[key]['ordinary']
                _, forced = outcomes[key]['response_pressure']
                results.append(dict(family=family, fit_law=law, test_law=test, draw=draw, menu=menu, method=method,
                                    nominated=candidate, confirmed=approved, mode=mode, changed_mode=mode != raw_mode,
                                    observed_fitting_losses=observed, pilot_net=pilot_effects,
                                    checked_pairs=pairs, checked_avoided=helped, checked_induced=hurt,
                                    total_cost=fit_cost + pilot_cost + check_cost, ordinary_gain=gain,
                                    ordinary_losses=harm, forced_losses=forced))
    return results


def examine(work):
    family, shard, _signature = work
    target = design.DRAWS[shard + OFFSET * design.SHARDS[family]]
    return [item for row in registered_cases(design, ARMS, *work)
            if row['draw'] == target and row['regime'] in LAWS for item in evaluate(row)]


def report(cache, output):
    assets = read_json(cache)
    jobs = [(family, index, assets[f'context-repair-shard-{family}-{index}'])
            for family, spec in design.FAMILIES.items() if spec.qualified for index in range(SHARDS)]
    with ProcessPoolExecutor(max_workers=2) as pool:
        draws = [record for group in pool.map(examine, jobs, chunksize=1) for record in group]
    matches, cells = defaultdict(list), []
    fields = ('family', 'fit_law', 'test_law', 'menu', 'method')
    for row in draws:
        matches[tuple(row[field] for field in fields)].append(row)
    for key, group in sorted(matches.items()):
        cells.append(dict(zip(fields, key, strict=True), draws=len(group), assessments=ASSESS_RESETS * len(group),
                          confirmed=sum(row['confirmed'] is not None for row in group),
                          changed_mode=sum(row['changed_mode'] for row in group),
                          mean_cost=mean(row['total_cost'] for row in group), ordinary_gain=mean(row['ordinary_gain'] for row in group),
                          **{name: sum(row[name] for row in group) for name in
                             ('ordinary_losses', 'forced_losses', 'checked_avoided', 'checked_induced')}))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / 'cells.csv', cells)
    write_csv(output / 'draws.csv', draws)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    report(**vars(parser.parse_args()))
