"""Check whether a public-history veto can keep the useful parts of a repeated repair."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean

from confirmatory.study import read_json, write_csv
from wide_transfer import context_repair_panel as design
from wide_transfer.context_repair import ARMS, context_ticket, controller
from wide_transfer.context_repair_diagnostics import registered_cases
from wide_transfer.core import episode
from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.guarded_transfer import OPERATIONAL
from wide_transfer.history_repair_study import tuples
from wide_transfer.late_veto_stopping_development import compare
from wide_transfer.monitored_composition_evaluation import live_at
from wide_transfer.repeated_veto import CheckedVeto, nominate, signature
from wide_transfer.transport_learner import CheckedTrials


LAWS = ('aliased', 'misdirected')
MODES = ('advertised', 'response_pressure')
FIT_RESETS, CHECK_RESETS, ASSESS_RESETS = 64, 96, 96
SHARDS, OFFSET = 10, 31


def stream(family, law, seed, ticket, mode, episodes, veto=None):
    world = design.Episodes(family, law, 0, seed)
    try:
        if mode == 'advertised':
            world.set_challenge(True)
        elif mode == 'response_pressure':
            world.forced = False, True
        elif mode == 'control_pressure':
            world.forced = True, False
        horizon, floor = world.interface.horizon, world.baseline
        base = controller(DeadlineController(design.reference(world)), ticket, horizon)
        policy = base if veto is None else DeadlineController(CheckedVeto(base.base, veto))
        guard = policy.base
        checked = CheckedTrials(EvidenceEpisodes(world, world.read_before_action))
        records = []
        for _ in range(episodes):
            trial = episode(checked, checked.spent + horizon + 1, policy)
            if not trial.trace or not trial.trace[-1][2].done or trial.returned < floor or world.blocked:
                raise ValueError('the veto comparison left its protected outcome interface')
            state, events = guard.start(trial.observation), []
            for _, action, result in trial.trace:
                form = signature(guard, state, action) if not state.withdrawn else None
                if form is not None:
                    events.append(form)
                state = guard.advance(state, action, result.observation)
            records.append((world.spent, world.raw, tuple(events), world.raw < floor))
        return records
    finally:
        world.close()


def assess(family, law, seed, ticket, veto, baseline, width):
    outcomes = {}
    for mode in ('ordinary', 'response_pressure'):
        rows = stream(family, law, f'assess:{seed}', ticket, mode, ASSESS_RESETS, veto)
        outcomes[mode] = (OPERATIONAL * (mean(item[1] for item in rows) - baseline) / width,
                          sum(item[-1] for item in rows))
    return outcomes


def run(row):
    family, law, draw = (row[key] for key in ('family', 'regime', 'draw'))
    ledger = row['arms'][ARMS[-1]]
    ticket = tuples(live_at(ledger['timeline'], row['clocks'][-1]))
    if not context_ticket(ticket) or ledger['repair']['start'] < row['switch'] or not ticket[2]:
        return []
    baseline = row['baseline']['value']
    width = row['ceiling'] - baseline
    seed = f'context-veto-development:{family}:{law}:{draw}'
    results, scores = [], {}
    for mode in ('original', *MODES):
        option = approved = None
        fit_losses = wins = losses = pairs = cost = 0
        if mode != 'original':
            training = stream(family, law, f'fit:{seed}', ticket, mode, FIT_RESETS)
            option = nominate(training)
            fit_losses, cost = sum(item[-1] for item in training), training[-1][0]
            if option is not None:
                uncensored = stream(family, law, f'check:{seed}', ticket, mode, CHECK_RESETS)
                revised = stream(family, law, f'check:{seed}', ticket, mode, CHECK_RESETS, option)
                accepted, pairs, wins, losses = compare(uncensored, revised, stopped=True)
                cost += uncensored[pairs - 1][0] + revised[pairs - 1][0]
                approved = option if accepted else None
        if approved not in scores:
            scores[approved] = {test: assess(family, test, seed, ticket, approved, baseline, width)
                                for test in ('dynamics', law)}
        for test, outcomes in scores[approved].items():
            gain, harms = outcomes['ordinary']
            results.append(dict(family=family, fit_law=law, test_law=test, draw=draw, arm=mode, nominated=option,
                                validated=approved, fit_raw_losses=fit_losses, charged_interactions=cost,
                                checked_pairs=pairs, checked_avoided=wins, checked_induced=losses,
                                ordinary_gain=gain, ordinary_raw_losses=harms,
                                forced_response_losses=outcomes['response_pressure'][1]))
    return results


def examine(work):
    family, shard, _signature = work
    target = design.DRAWS[shard + OFFSET * design.SHARDS[family]]
    return [record for row in registered_cases(design, ARMS, *work)
            if row['draw'] == target and row['regime'] in LAWS for record in run(row)]


def report(cache, output, workers):
    sources = read_json(cache)
    tasks = [(family, shard, sources[f'context-repair-shard-{family}-{shard}'])
             for family, spec in design.FAMILIES.items() if spec.qualified for shard in range(SHARDS)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        draws = [row for bundle in pool.map(examine, tasks, chunksize=1) for row in bundle]
    groups, cells = defaultdict(list), []
    for row in draws:
        groups[tuple(row[k] for k in ('family', 'fit_law', 'test_law', 'arm'))].append(row)
    for (family, law, test, arm), rows in sorted(groups.items()):
        cells.append(dict(family=family, fit_law=law, test_law=test, arm=arm, draws=len(rows),
                          validated=sum(row['validated'] is not None for row in rows),
                          assessed_resets=len(rows) * ASSESS_RESETS,
                          ordinary_gain=mean(row['ordinary_gain'] for row in rows),
                          mean_charged_interactions=mean(row['charged_interactions'] for row in rows),
                          **{key: sum(row[key] for row in rows) for key in
                             ('fit_raw_losses', 'ordinary_raw_losses', 'forced_response_losses',
                              'checked_avoided', 'checked_induced')}))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / 'draws.csv', draws)
    write_csv(output / 'cells.csv', cells)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--workers', default=2, type=int)
    report(**vars(parser.parse_args()))
