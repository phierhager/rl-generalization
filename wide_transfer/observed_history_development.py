"""Discover a decision cue and relevant public history in protected replays."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from random import Random
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer import protected_prefix_panel as design
from wide_transfer.delayed_reading_development import (
    LAWS, PULSES, SHARDS, Episodes, assess, history_scope, hold_reference,
)
from wide_transfer.decision_history import METHODS, ResponsePolicy, collect, fit, history_role
from wide_transfer.disagreement_event_development import audit_policy, event_policy
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.feedback_composition import cutoff
from wide_transfer.monitored_composition_evaluation import live_at
from wide_transfer.monitored_stage_counts import verified_shard
from wide_transfer.protected_prefix_study import roster
from wide_transfer.protected_prefix_transfer import ARMS


def evaluate(row):
    family, law, draw = row['family'], row['regime'], row['draw']
    outcome = row['arms'][ARMS[2]]
    repair, clock = outcome['repair'], row['clocks'][1]
    lease = live_at(outcome['timeline'], clock)
    identity = dict(family=family, law=law, draw=draw)
    eligible = (lease is not None and repair is not None and repair['parent'] is not None and repair['approved']
                and row['switch'] <= repair['start'] <= repair['finish'] <= clock
                and lease == live_at(outcome['timeline'], repair['finish']))
    if not eligible:
        return [dict(identity, method=method, eligible=False) for method in METHODS]
    seed = f'observed-history:{family}:{law}:{draw}'
    pulses = PULSES if Random(seed).getrandbits(1) else PULSES[::-1]
    width = row['ceiling'] - row['baseline']['value']
    world = Episodes(family, law, f'fit:{seed}', pulses)
    try:
        horizon, floor = world.interface.horizon, world.baseline
        reference = hold_reference(world)
        parent = repair['parent']
        base = event_policy(reference, parent, horizon, None)
        start = cutoff(parent)
        records, attempts, frequencies, cost = collect(world, base, start, seed, lambda _trial: world.raw)
    finally:
        world.close()

    scope = partial(history_scope, role_key=history_role)
    cells = []
    for method in METHODS:
        rules, selected = fit(records, attempts, frequencies, floor, seed, method)
        policy = DeadlineController(ResponsePolicy(base, horizon, start, rules))
        gain, loss = assess(family, law, seed, pulses, policy, False, width)
        world = Episodes(family, law, f'audit:{seed}', pulses)
        try:
            guarded, approved, _, charge, audit_losses = audit_policy(world, reference, policy, seed, scope)
        finally:
            world.close()
        value, guarded_losses = assess(family, law, seed, pulses, guarded, True, width)
        cells.append(dict(identity, method=method, eligible=True, cues=tuple(attempts), selected=selected,
                          fit_interactions=cost, assessed_gain=gain, assessed_losses=loss, approved=approved,
                          audit_interactions=charge, audit_losses=audit_losses,
                          released_gain=value if approved else 0., released_losses=guarded_losses if approved else 0))
    return cells


def cases(source):
    seal = design.lock()
    for family, specification in design.FAMILIES.items():
        if not specification.qualified:
            continue
        for shard in range(SHARDS):
            target = design.DRAWS[shard + 12 * design.SHARDS[family]]
            expected = set(roster(design, family, shard))
            path = source / f'{family}-{shard}.jsonl.gz'
            _, rows = verified_shard(path, seal)
            for row in rows:
                identity = row['family'], row['regime'], row['draw']
                expected.remove(identity)
                if identity[1] in LAWS and identity[2] == target:
                    yield row
            if expected:
                raise ValueError(f'the original shard omitted registered identities in {path.name}')


def report(source, output):
    with ProcessPoolExecutor(max_workers=2) as executor:
        rows = [row for batch in executor.map(evaluate, cases(source), chunksize=1) for row in batch]
    groups, cells = defaultdict(list), []
    for row in rows:
        groups[row['family'], row['law'], row['method']].append(row)
    for (family, law, method), group in groups.items():
        sample = [row for row in group if row['eligible']]
        if len(group) != SHARDS or not sample:
            raise ValueError('the observed-history comparison has an incomplete draw group')
        data = dict(family=family, law=law, method=method, draws=len(group), eligible=len(sample),
                    nominated=sum(bool(row['selected']) for row in sample),
                    retained_history=sum(any(name != 'current' for _, name, _ in row['selected']) for row in sample),
                    approved=sum(row['approved'] for row in sample))
        for key in ('fit_interactions', 'audit_interactions', 'assessed_gain', 'released_gain'):
            data[key] = mean(row[key] for row in sample)
        for key in ('assessed_losses', 'audit_losses', 'released_losses'):
            data[key] = sum(row[key] for row in sample)
        cells.append(data)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / 'draws.csv', rows)
    write_csv(output / 'cells.csv', cells)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    report(**vars(parser.parse_args()))
