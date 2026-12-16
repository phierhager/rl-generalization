"""Compare a repeated response proposal with the same fit limited to one use per role."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer import history_repair_panel as design
from wide_transfer.anticipatory_probe_development import SHARDS
from wide_transfer.context_balanced_probes import DISCOVERY_RESETS, ROUNDS, discover_history, learned_rules, sample
from wide_transfer.core import episode
from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.decision_history import METHODS, ResponsePolicy, history_role, probe_actions
from wide_transfer.disagreement_event_development import audit_policy
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.event_timed_repair import compile_program
from wide_transfer.feedback_composition import cutoff
from wide_transfer.guarded_transfer import OPERATIONAL
from wide_transfer.history_qualification import history_scope
from wide_transfer.history_repair_evaluation import responses
from wide_transfer.history_repair_study import tuples
from wide_transfer.monitored_composition_evaluation import live_at
from wide_transfer.monitored_stage_counts import verified_shard
from wide_transfer.protected_prefix_study import roster
from wide_transfer.repeated_response import RepeatedResponsePolicy
from wide_transfer.transport_learner import CheckedTrials


LAWS = ('dynamics', 'aliased', 'misdirected')
ASSESSMENTS = 48
MODES = {'once_per_role': ResponsePolicy, 'reuse_role': RepeatedResponsePolicy}


def assess(family, law, seed, policy, guarded, width, *, make=design.Episodes):
    world = make(family, law, 0, seed)
    try:
        environment = EvidenceEpisodes(world, world.read_before_action) if guarded else world
        checked = CheckedTrials(environment)
        payoffs, execution = [], []
        for _ in range(ASSESSMENTS):
            trial = episode(checked, checked.spent + world.interface.horizon + 1, policy)
            if world.blocked or trial.returned < world.baseline or not 0 <= world.raw <= 1:
                raise ValueError('the repeated response left its protected outcome envelope')
            payoffs.append(world.raw)
            if guarded:
                execution.append(responses(trial, policy))
        return (OPERATIONAL * (mean(payoffs) - world.baseline) / width,
                sum(value < world.baseline for value in payoffs), sum(count >= 3 for count in execution))
    finally:
        world.close()


def evaluate(source):
    family, law, draw = (source[key] for key in ('family', 'regime', 'draw'))
    ledger = source['arms'][METHODS[-1]]
    repair, clock = ledger['repair'], source['clocks'][-1]
    data = dict(family=family, law=law, draw=draw)
    if not (repair and repair['approved'] and source['switch'] <= repair['start'] <= repair['finish'] <= clock
            and live_at(ledger['timeline'], clock) == live_at(ledger['timeline'], repair['finish'])):
        return [dict(data, mode=mode, eligible=False) for mode in MODES]
    seed = f'repeated-response-development:{family}:{law}:{draw}'
    parent = tuples(repair['parent'])
    width = source['ceiling'] - source['baseline']['value']
    world = design.Episodes(family, law, 0, f'discover:{seed}')
    try:
        horizon, floor = world.interface.horizon, world.baseline
        reference = DeadlineController(design.reference(world))
        base = compile_program(reference, parent, horizon) if parent is not None else reference
        start = cutoff(parent) if parent is not None else 0
        cues, signals, _, _ = discover_history(
            world, base, start, lambda _trial: world.raw, DISCOVERY_RESETS * (horizon + 1))
        if world.blocked:
            raise ValueError('a predecessor discovery attempted an unprotected command')
        cost = world.spent
    finally:
        world.close()
    world = design.Episodes(family, law, 0, f'fit:{seed}')
    try:
        limit = ROUNDS * len(cues) * len(probe_actions(world.interface)) * (horizon + 1)
        records, counts, _ = sample(world, base, start, cues, signals, seed, lambda _trial: world.raw,
                                    limit, stratified=True)
        if world.blocked:
            raise ValueError('a repeated response fit attempted an unprotected command')
        charged = world.spent
        rules, selected = learned_rules(records, counts, signals, floor)
    finally:
        world.close()

    rows = []
    scope = partial(history_scope, role_key=history_role)
    for mode, policy_class in MODES.items():
        candidate = DeadlineController(policy_class(base, horizon, start, rules))
        ungated, unguarded_losses, _ = assess(family, law, f'assess:{seed}', candidate, False, width)
        world = design.Episodes(family, law, 0, f'audit:{seed}')
        try:
            guarded, approved, _, audit, audit_losses = audit_policy(world, reference, candidate, seed, scope)
        finally:
            world.close()
        gain, losses, third = assess(family, law, f'assess:{seed}', guarded, True, width)
        rows.append(dict(data, mode=mode, eligible=True, selected=selected, parent=parent is not None,
                         fit_interactions=cost + charged, audit_interactions=audit, audit_losses=audit_losses,
                         unguarded_gain=ungated, unguarded_losses=unguarded_losses, approved=approved,
                         released_gain=gain if approved else 0., released_losses=losses if approved else 0,
                         three_executed=third if approved else 0))
    return rows


def cases(source, cohort=32):
    seal = design.lock()
    for family, spec in design.FAMILIES.items():
        if not spec.qualified:
            continue
        for shard in range(SHARDS):
            target = design.DRAWS[shard + cohort * design.SHARDS[family]]
            expected = set(roster(design, family, shard))
            _, rows = verified_shard(source / f'{family}-{shard}.jsonl.gz', seal)
            for row in rows:
                identity = row['family'], row['regime'], row['draw']
                expected.remove(identity)
                if identity[1] in LAWS and identity[2] == target:
                    yield row
            if expected:
                raise ValueError('a disclosed source shard omitted original outcomes')


def report(source, output):
    with ProcessPoolExecutor(max_workers=2) as pool:
        draws = [row for batch in pool.map(evaluate, cases(source)) for row in batch]
    cells = []
    for family, law, mode in sorted({(row['family'], row['law'], row['mode']) for row in draws}):
        roster = [row for row in draws if (row['family'], row['law'], row['mode']) == (family, law, mode)]
        eligible = [row for row in roster if row['eligible']]
        if len(roster) != SHARDS:
            raise ValueError('the development comparison changed its roster')
        if eligible:
            cells.append(dict(family=family, law=law, mode=mode, draws=len(roster), eligible=len(eligible),
                              approved=sum(row['approved'] for row in eligible),
                              exposures=ASSESSMENTS * sum(row['approved'] for row in eligible),
                              three_executed=sum(row['three_executed'] for row in eligible),
                              audit_losses=sum(row['audit_losses'] for row in eligible),
                              unguarded_losses=sum(row['unguarded_losses'] for row in eligible),
                              released_losses=sum(row['released_losses'] for row in eligible),
                              unguarded_gain=mean(row['unguarded_gain'] for row in eligible),
                              released_gain=mean(row['released_gain'] for row in eligible)))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / 'draws.csv', draws)
    write_csv(output / 'cells.csv', cells)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    report(**vars(parser.parse_args()))
