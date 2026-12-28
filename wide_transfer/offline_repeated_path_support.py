"""Measure repeated policy paths that single-intervention fitting logs cannot cover."""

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
from wide_transfer.decision_guard import EvidenceEpisodes, observed_changes
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.event_timed_repair import compile_program
from wide_transfer.guarded_transfer import OPERATIONAL
from wide_transfer.history_repair_study import tuples
from wide_transfer.monitored_composition_evaluation import live_at
from wide_transfer.transport_learner import CheckedTrials


LAWS = ('dynamics', 'aliased', 'misdirected')
RESETS, SHARDS, OFFSET = 64, 10, 39


def original_log_support(family, law, seed, parent, receipt):
    """Verify the action paths the fitting process could record."""
    world = design.Episodes(family, law, 0, seed)
    try:
        reference = DeadlineController(design.reference(world))
        baseline = compile_program(reference, parent, world.interface.horizon) if parent is not None else reference
    finally:
        world.close()
    paths = [*receipt['discovery'], *(entry[-1] for entry in receipt['interventions'])]
    for observation, steps, _raw in paths:
        state, changes = baseline.representation.start(observation), 0
        for remaining, action, outcome in steps:
            changes += action != baseline.action(state, remaining)
            state = baseline.representation.advance(state, action, outcome[0])
        if changes > 1:
            raise ValueError('the protected fitting log added a later deviation beyond its randomized decision')
    return len(paths)


def evaluate(family, law, seed, ticket, parent, *, follow_parent=False):
    world = design.Episodes(family, law, 0, seed)
    try:
        reference = DeadlineController(design.reference(world))
        horizon, floor = world.interface.horizon, world.baseline
        base = compile_program(reference, parent, horizon) if parent is not None else reference
        checked = CheckedTrials(world if follow_parent else EvidenceEpisodes(world, world.read_before_action))
        policy = base if follow_parent else controller(reference, ticket, horizon)
        rewards, single_change_paths, unsupported = [], [], []
        for _ in range(RESETS):
            trial = episode(checked, checked.spent + horizon + 1, policy)
            if not trial.trace or not trial.trace[-1][2].done or trial.returned < floor or world.blocked:
                raise ValueError('the replay needs complete protected candidate rollouts')
            raw = world.raw
            rewards.append(raw)
            if not follow_parent:
                if len(observed_changes(trial, base)) >= 2:
                    unsupported.append(raw)
                else:
                    single_change_paths.append(raw)
        return mean(rewards), single_change_paths, unsupported
    finally:
        world.close()


def run(row):
    family, law, draw = (row[key] for key in ('family', 'regime', 'draw'))
    seed = f'single-intervention-support:{family}:{law}:{draw}'
    arms = ARMS[1:]
    tickets = {arm: tuples(live_at(row['arms'][arm]['timeline'], row['clocks'][-1])) for arm in arms}
    if not all(map(context_ticket, tickets.values())):
        return []
    if len({ticket[1:3] for ticket in tickets.values()}) != 1:
        raise ValueError('paired offers must share the registered fitting evidence')
    parent = tickets[arms[0]][1]
    receipt = row['arms'][arms[0]]['repair']['history_log']
    logged_paths = original_log_support(family, law, seed, parent, receipt)
    parent_value, _, _ = evaluate(family, law, seed, None, parent, follow_parent=True)
    floor = row['baseline']['value']
    width = row['ceiling'] - floor
    results = []
    for arm, ticket in tickets.items():
        value, fitting_compatible, unsupported = evaluate(family, law, seed, ticket, parent)
        mass = len(unsupported) / RESETS
        compatible_credit = sum(fitting_compatible) / RESETS
        lower, upper = compatible_credit - parent_value, compatible_credit + mass - parent_value
        if not lower - 1e-12 <= value - parent_value <= upper + 1e-12:
            raise ValueError('the zero-support payoff envelope must contain the actual candidate payoff')
        results.append(dict(family=family, law=law, arm=arm, draw=draw, episodes=RESETS, logged_paths=logged_paths,
                            unsupported=len(unsupported),
                            unsupported_raw_losses=sum(reward < floor for reward in unsupported),
                            total_raw_losses=sum(reward < floor for reward in (*fitting_compatible, *unsupported)),
                            unsupported_mass_above_risk_limit=mass > .05, gain_over_parent=value - parent_value,
                            ideal_supported_gain_lower=lower, ideal_supported_gain_upper=upper,
                            offered_oracle_gain_share=OPERATIONAL * (value - floor) / width))
    return results


def examine(job):
    family, shard, _signature = job
    draw = design.DRAWS[OFFSET * design.SHARDS[family] + shard]
    return [item for row in registered_cases(design, ARMS, *job)
            if row['draw'] == draw and row['regime'] in LAWS for item in run(row)]


def report(cache, output):
    metadata = read_json(cache)
    tasks = [(family, shard, metadata[f'context-repair-shard-{family}-{shard}'])
             for family, spec in design.FAMILIES.items() if spec.qualified for shard in range(SHARDS)]
    with ProcessPoolExecutor(max_workers=2) as pool:
        draws = [item for batch in pool.map(examine, tasks, chunksize=1) for item in batch]
    groups, cells = defaultdict(list), []
    for row in draws:
        groups[row['family'], row['law'], row['arm']].append(row)
    for (family, law, arm), sample in sorted(groups.items()):
        cells.append(dict(family=family, law=law, arm=arm, draws=len(sample),
                          gain_positive_in_fixture=sum(row['gain_over_parent'] > 0. for row in sample),
                          bound_can_certify_gain=sum(row['ideal_supported_gain_lower'] > 0. for row in sample),
                          **{name: mean(row[name] for row in sample) for name in
                             ('offered_oracle_gain_share', 'gain_over_parent', 'ideal_supported_gain_lower')},
                          **{name: sum(row[name] for row in sample) for name in
                             ('episodes', 'logged_paths', 'unsupported', 'unsupported_raw_losses', 'total_raw_losses',
                              'unsupported_mass_above_risk_limit')}))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / 'cells.csv', cells)
    write_csv(output / 'draws.csv', draws)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    report(**vars(parser.parse_args()))
