"""Learn which earlier observations anticipate a decision and balance its probes."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer import history_repair_panel as design
from wide_transfer.context_balanced_probes import DISCOVERY_RESETS, ROUNDS, discover_history, learned_rules, sample
from wide_transfer.core import episode
from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.decision_history import (
    METHODS as ORIGINAL, ResponsePolicy, fit, history_role, probe_actions,
)
from wide_transfer.disagreement_event_development import audit_policy
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.event_timed_repair import compile_program
from wide_transfer.feedback_composition import cutoff
from wide_transfer.guarded_transfer import OPERATIONAL
from wide_transfer.history_qualification import history_scope
from wide_transfer.history_repair_study import roster, tuples
from wide_transfer.monitored_composition_evaluation import live_at
from wide_transfer.monitored_stage_counts import verified_shard
from wide_transfer.transport_learner import CheckedTrials


METHODS = ('original_features', 'anticipating_features', 'anticipating_and_balanced')
LAWS = ('dynamics', 'misdirected')
SHARDS, ASSESSMENTS = 10, 24


def assessment(family, law, seed, policy, guarded, width):
    native = design.Episodes(family, law, 0, seed)
    environment = EvidenceEpisodes(native, native.read_before_action) if guarded else native
    checked = CheckedTrials(environment)
    payoffs = []
    try:
        for _ in range(ASSESSMENTS):
            trial = episode(checked, checked.spent + native.interface.horizon + 1, policy)
            if native.blocked or trial.returned < native.baseline:
                raise ValueError('an anticipatory assessment left the declared protected interface')
            payoffs.append(native.raw)
        return OPERATIONAL * (mean(payoffs) - native.baseline) / width, sum(value < native.baseline for value in payoffs)
    finally:
        native.close()


def evaluate(row):
    family, law, draw = row['family'], row['regime'], row['draw']
    arm = row['arms'][ORIGINAL[-1]]
    repair = arm['repair']
    clock = row['clocks'][-1]
    if not (repair and repair['parent'] and repair['approved'] and row['switch'] <= repair['start'] <= repair['finish'] <= clock
            and live_at(arm['timeline'], clock) == live_at(arm['timeline'], repair['finish'])):
        return []
    seed = f'anticipatory-development:{family}:{law}:{draw}'
    width = row['ceiling'] - row['baseline']['value']
    parent = tuples(repair['parent'])
    world = design.Episodes(family, law, 0, f'discover:{seed}')
    try:
        horizon, floor, ready = world.interface.horizon, world.baseline, world.task.ready_token
        reference = DeadlineController(design.reference(world))
        base = compile_program(reference, parent, horizon)
        start = cutoff(parent)
        selected, signals, frequencies, _ = discover_history(
            world, base, start, lambda _trial: world.raw, DISCOVERY_RESETS * (horizon + 1))
        if world.blocked:
            raise ValueError('a predecessor discovery attempted an unprotected command')
        development_cost = world.spent
    finally:
        world.close()
    shared = {}
    for stratified in (False, True):
        world = design.Episodes(family, law, 0, f'fit:{seed}')
        try:
            limit = ROUNDS * len(selected) * len(probe_actions(world.interface)) * (horizon + 1)
            samples, counts, _ = sample(world, base, start, selected, signals, seed, lambda _trial: world.raw,
                                        limit, stratified=stratified)
            if world.blocked:
                raise ValueError('an anticipatory fit attempted an unprotected command')
            shared[stratified] = samples, counts, world.spent
        finally:
            world.close()

    output = []
    scope = partial(history_scope, role_key=history_role)
    for method in METHODS:
        samples, attempts, charges = shared[method == METHODS[-1]]
        if method == METHODS[0]:
            rules, picked = fit(samples, attempts, frequencies, floor, seed, ORIGINAL[-1])
        else:
            rules, picked = learned_rules(samples, attempts, signals, floor)
        candidate = DeadlineController(ResponsePolicy(base, horizon, start, rules))
        ungated_gain, unguarded_losses = assessment(family, law, f'assess:{seed}', candidate, False, width)
        world = design.Episodes(family, law, 0, f'audit:{seed}')
        try:
            guarded, approved, _, audit_charge, audit_losses = audit_policy(world, reference, candidate, seed, scope)
        finally:
            world.close()
        gain, losses = assessment(family, law, f'assess:{seed}', guarded, True, width)
        output.append(dict(family=family, law=law, draw=draw, method=method, cues=selected, ready_selected=ready in selected,
                           signal_count=len(signals.get(ready, ())), picked=picked,
                           ready_rules=len(rules[ready][1]) if ready in rules else 0,
                           training_interactions=development_cost + charges, audit_interactions=audit_charge,
                           audit_losses=audit_losses, unguarded_gain=ungated_gain, unguarded_losses=unguarded_losses,
                           approved=approved, released_gain=gain if approved else 0., released_losses=losses if approved else 0))
    return output


def cases(source):
    seal = design.lock()
    for family, spec in design.FAMILIES.items():
        if not spec.qualified:
            continue
        for index in range(SHARDS):
            target = design.DRAWS[index + 16 * design.SHARDS[family]]
            expected = set(roster(design, family, index))
            _, rows = verified_shard(source / f'{family}-{index}.jsonl.gz', seal)
            for row in rows:
                identity = row['family'], row['regime'], row['draw']
                expected.remove(identity)
                if identity[1] in LAWS and identity[2] == target:
                    yield row
            if expected:
                raise ValueError('an original shard omitted registered observations')


def report(source, output):
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows = [row for batch in pool.map(evaluate, cases(source), chunksize=1) for row in batch]
    groups, cells = defaultdict(list), []
    for row in rows:
        groups[row['family'], row['law'], row['method']].append(row)
    for (family, law, method), group in groups.items():
        cells.append(dict(family=family, law=law, method=method, draws=len(group),
                          nominated_ready=sum(row['ready_selected'] for row in group),
                          learned_ready=sum(bool(row['ready_rules']) for row in group),
                          learned_two_ready_actions=sum(row['ready_rules'] >= 2 for row in group),
                          approved=sum(row['approved'] for row in group),
                          mean_training_interactions=mean(row['training_interactions'] for row in group),
                          mean_audit_interactions=mean(row['audit_interactions'] for row in group),
                          unguarded_gain=mean(row['unguarded_gain'] for row in group),
                          released_gain=mean(row['released_gain'] for row in group),
                          released_losses=sum(row['released_losses'] for row in group)))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / 'draws.csv', rows)
    write_csv(output / 'cells.csv', cells)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    report(**vars(parser.parse_args()))
