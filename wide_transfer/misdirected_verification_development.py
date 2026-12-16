"""Study a protected mode that exposes losses unaffected by the proposed policy repair."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from random import Random
from statistics import mean

from confirmatory.study import read_json, write_csv
from wide_transfer import context_repair_panel as design
from wide_transfer.adaptive_context_veto_development import allocate
from wide_transfer.context_repair import ARMS, context_ticket
from wide_transfer.context_repair_diagnostics import registered_cases
from wide_transfer.context_veto_development import ASSESS_RESETS, CHECK_RESETS, FIT_RESETS, LAWS, assess, stream
from wide_transfer.history_repair_study import tuples
from wide_transfer.monitored_composition_evaluation import live_at
from wide_transfer.paired_mode_evidence import verify_modes
from wide_transfer.repeated_veto import matches


MODES = ('ordinary', 'advertised', 'response_pressure')
MODIFIED_MODE, COMMON_LOSS = 'advertised', .60
OFFSET, SHARDS = 36, 8


def mask(seed, count, mode, modified):
    rng = Random(f'paired-common-loss:{seed}:{mode}')
    return tuple(modified and mode == MODIFIED_MODE and rng.random() < COMMON_LOSS for _ in range(count))


def streams_for_check(family, law, seed, ticket, veto):
    streams = {}
    for mode in MODES:
        original = stream(family, law, f'check:{seed}:{mode}', ticket, mode, CHECK_RESETS)
        revised = stream(family, law, f'check:{seed}:{mode}', ticket, mode, CHECK_RESETS, veto)
        previous = 0
        pairs = []
        for before, after in zip(original, revised, strict=True):
            charge = before[0] + after[0]
            reached = any(matches(event, veto) for event in before[2])
            pairs.append((before[-1], after[-1], charge - previous, reached))
            previous = charge
        streams[mode] = pairs
    return streams


def evaluate(row, prefix):
    family, law, draw = (row[key] for key in ('family', 'regime', 'draw'))
    ledger = row['arms'][ARMS[-1]]
    ticket = tuples(live_at(ledger['timeline'], row['clocks'][-1]))
    if not context_ticket(ticket) or ledger['repair']['start'] < row['switch'] or not ticket[2]:
        return []
    seed = f'misdirected-verification:{family}:{law}:{draw}'
    baseline = row['baseline']['value']
    width = row['ceiling'] - baseline
    fit = {mode: stream(family, law, f'fit:{seed}:{mode}', ticket, mode, FIT_RESETS) for mode in MODES}
    veto, _selected, counts, _, fit_cost = allocate(fit, seed, 'balanced')
    if veto is None:
        return []
    check = streams_for_check(family, law, seed, ticket, veto)
    output, assessments = [], {}
    for modified in (False, True):
        rates, trial_bank = {}, {}
        for mode, planned in check.items():
            fitting = fit[mode][:counts[mode]]
            concealed = mask(f'fit:{seed}', len(fitting), mode, modified)
            matched = [(item[-1], extra) for item, extra in zip(fitting, concealed, strict=True)
                       if any(matches(event, veto) for event in item[2])]
            if prefix:
                decoy = modified and mode == MODIFIED_MODE
                rates[mode] = mean(old or decoy for old, _ in matched) if matched else 0.
            else:
                rates[mode] = sum(old or extra for old, extra in matched) / len(fitting)
            common = mask(f'check:{seed}', CHECK_RESETS, mode, modified)
            if prefix:
                common = tuple(modified and mode == MODIFIED_MODE and row[-1] for row in planned)
            trial_bank[mode] = [(old or extra, new or extra, cost)
                                for (old, new, cost, _), extra in zip(planned, common, strict=True)]
        selected = max(MODES, key=rates.get)
        schedules = ('fixed', 'balanced', 'adaptive') if prefix else ('fixed', 'adaptive')
        for schedule in schedules:
            approved, pairs, saved, induced, cost, chosen = verify_modes(trial_bank, selected, schedule, seed, CHECK_RESETS)
            for test in ('dynamics', law):
                key = test, approved
                if key not in assessments:
                    assessments[key] = assess(family, test, seed, ticket, veto if approved else None, baseline, width)
                gain, raw = assessments[key]['ordinary']
                _, forced = assessments[key]['response_pressure']
                output.append(dict(family=family, fit_law=law, test_law=test, draw=draw, common_mode_loss=modified,
                                   schedule=schedule, selected_mode=selected, confirmed=approved, fit_cost=fit_cost,
                                   check_cost=cost, pairs=pairs, checked_avoided=saved, checked_induced=induced,
                                   advertised_pairs=chosen.count(MODIFIED_MODE), aligned_pairs=chosen.count('response_pressure'),
                                   gain=gain, ordinary_losses=raw, forced_losses=forced))
    return output


def examine(job, prefix):
    family, shard, _signature = job
    offset = 37 if prefix else OFFSET
    identity = design.DRAWS[offset * design.SHARDS[family] + shard]
    return [result for row in registered_cases(design, ARMS, *job)
            if row['draw'] == identity and row['regime'] in LAWS for result in evaluate(row, prefix)]


def report(cache, output, prefix=False):
    assets = read_json(cache)
    tasks = [(family, shard, assets[f'context-repair-shard-{family}-{shard}'])
             for family, spec in design.FAMILIES.items() if spec.qualified for shard in range(SHARDS)]
    with ProcessPoolExecutor(max_workers=2) as pool:
        draws = [line for bundle in pool.map(partial(examine, prefix=prefix), tasks) for line in bundle]
    groups, cells = defaultdict(list), []
    keys = ('family', 'fit_law', 'test_law', 'common_mode_loss', 'schedule')
    for row in draws:
        groups[tuple(row[key] for key in keys)].append(row)
    for key, rows in sorted(groups.items()):
        cells.append(dict(zip(keys, key, strict=True), draws=len(rows), assessments=ASSESS_RESETS * len(rows),
                          confirmed=sum(row['confirmed'] for row in rows),
                          selected_advertised=sum(row['selected_mode'] == MODIFIED_MODE for row in rows),
                          **{field: mean(row[field] for row in rows) for field in
                             ('check_cost', 'pairs', 'aligned_pairs', 'gain')},
                          **{field: sum(row[field] for row in rows) for field in
                             ('ordinary_losses', 'forced_losses', 'checked_avoided', 'checked_induced')}))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / 'cells.csv', cells)
    write_csv(output / 'draws.csv', draws)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--prefix', action='store_true')
    report(**vars(parser.parse_args()))
