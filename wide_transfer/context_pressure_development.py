"""Check whether protected reset modes expose losses of released repeated policies."""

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
from wide_transfer.history_repair_evaluation import responses
from wide_transfer.history_repair_study import tuples
from wide_transfer.monitored_composition_evaluation import live_at
from wide_transfer.transport_learner import CheckedTrials


LAWS = ('dynamics', 'aliased', 'misdirected')
MODES = ('ordinary', 'advertised', 'control_pressure', 'response_pressure')
RESETS, SHARDS, OFFSET = 64, 12, 29


def assess(world, ticket):
    horizon, floor = world.interface.horizon, world.baseline
    policy = controller(DeadlineController(design.reference(world)), ticket, horizon)
    checked = CheckedTrials(EvidenceEpisodes(world, world.read_before_action))
    values, frequencies = [], []
    for _ in range(RESETS):
        trial = episode(checked, checked.spent + horizon + 1, policy)
        if not trial.trace or not trial.trace[-1][-1].done or trial.returned < floor or world.blocked:
            raise ValueError('the protected pressure trial failed to complete under the payout floor')
        values.append(world.raw)
        frequencies.append(responses(trial, policy))
    return mean(values), sum(value < floor for value in values), sum(n >= 3 for n in frequencies)


def run(row):
    family, law, draw = (row[key] for key in ('family', 'regime', 'draw'))
    arms = ARMS[1:]
    tickets = {arm: tuples(live_at(row['arms'][arm]['timeline'], row['clocks'][-1])) for arm in arms}
    if not all(map(context_ticket, tickets.values())):
        return []
    if len({ticket[1:3] for ticket in tickets.values()}) != 1:
        raise ValueError('the held-out paired releases must share the fitted decision program')
    seed = f'repeated-response-pressure:{family}:{law}:{draw}'
    records = []
    for arm, ticket in tickets.items():
        for mode in MODES:
            world = design.Episodes(family, law, 0, seed)
            try:
                if mode == 'advertised':
                    world.set_challenge(True)
                if mode in ('control_pressure', 'response_pressure'):
                    world.forced = (mode == 'control_pressure', mode == 'response_pressure')
                value, raw_losses, third = assess(world, ticket)
                records.append(dict(family=family, law=law, draw=draw, arm=arm, mode=mode, resets=RESETS,
                                    interactions=world.spent, raw_return=value, raw_losses=raw_losses,
                                    repeated_three=third))
            finally:
                world.close()
    return records


def examine(work):
    family, shard, _signature = work
    target = design.DRAWS[shard + OFFSET * design.SHARDS[family]]
    return [item for row in registered_cases(design, ARMS, *work)
            if row['regime'] in LAWS and row['draw'] == target for item in run(row)]


def report(cache, output, workers):
    assets = read_json(cache)
    tasks = [(family, shard, assets[f'context-repair-shard-{family}-{shard}'])
             for family, spec in design.FAMILIES.items() if spec.qualified for shard in range(SHARDS)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = [row for group in pool.map(examine, tasks, chunksize=1) for row in group]
    cells = []
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[name] for name in ('family', 'law', 'arm', 'mode'))].append(row)
    for (family, law, arm, mode), sample in sorted(groups.items()):
        cells.append(dict(family=family, law=law, arm=arm, mode=mode, selected_draws=SHARDS, matched_draws=len(sample),
                          exposed_draws=sum(row['raw_losses'] > 0 for row in sample),
                          raw_losses=sum(row['raw_losses'] for row in sample), resets=sum(row['resets'] for row in sample),
                          spent=sum(row['interactions'] for row in sample),
                          repeated_three=sum(row['repeated_three'] for row in sample),
                          raw_return=mean(row['raw_return'] for row in sample)))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / 'draws.csv', rows)
    write_csv(output / 'cells.csv', cells)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--workers', default=2, type=int)
    report(**vars(parser.parse_args()))
