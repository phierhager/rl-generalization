"""Test expressive headroom in archived event proposal banks with extra protected data."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations, product
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer import protected_prefix_panel as design
from wide_transfer.core import episode
from wide_transfer.disagreement_event_development import (
    EventAlternatives, alternatives, event_policy, restore_feedback,
)
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.event_timed_repair import EVENT
from wide_transfer.guarded_transfer import OPERATIONAL
from wide_transfer.monitored_composition_evaluation import live_at
from wide_transfer.monitored_stage_counts import verified_shard
from wide_transfer.protected_prefix_study import roster
from wide_transfer.protected_prefix_transfer import ARMS
from wide_transfer.transport_learner import CheckedTrials


LAWS = ('dynamics', 'misdirected')
METHODS = ('incumbent', 'same_bank', 'routed', 'routed_repeats')
SHARDS_PER_FAMILY = 16
FIT_RESETS, ASSESSMENT_RESETS = 24, 48


class RoutedEvent(EventAlternatives):
    """Choose the command attached to the observed trigger in a common window."""

    def __init__(self, reference, plan, span, rules, horizon, repeats):
        super().__init__(reference, plan, span, tuple(pattern for pattern, _ in rules), horizon)
        self.rules, self.repeats = rules, repeats

    def replacement(self, context, remaining):
        if not self.matches(context):
            return None
        observed = ('enter', context.observation), ('leave', context.previous)
        action = next(command for pattern, command in self.rules if pattern in observed)
        if action == self.reference.action(context.reference, remaining):
            return None
        return action if self.repeats or action not in context.deviations else None


def routes(log, parent, reference, horizon):
    if not log or not log['patterns']:
        return ()
    span = tuple(log['window'])
    planned = parent[0]
    hold = reference.action(reference.representation.start(log['paths'][0][0]), horizon)
    commands = {command for _, default, choices in planned
                for command in (default, *(value for _, value in choices)) if command is not None and command != hold}
    if not commands:
        return ()
    old = parent[1]
    patterns = list(dict.fromkeys(tuple(item) for item in log['patterns']))
    patterns.sort(key=lambda item: (item[0] == 'enter', sum(item[1] not in path[:span[0]] for path in log['paths'])),
                  reverse=True)
    if old is not None and old[0] == EVENT:
        anchor = tuple(old[-2:])
        patterns = [anchor, *(item for item in patterns if item != anchor)]
    nominated = patterns[:4]
    groups = [(pattern,) for pattern in nominated] + list(combinations(nominated, 2))
    return tuple((span, tuple(zip(group, actions, strict=True))) for group in groups
                 for actions in product(sorted(commands), repeat=len(group)))


def event_banks(reference, parent, log, horizon):
    basic = event_policy(reference, parent, horizon, None)
    same_bank = [event_policy(reference, parent, horizon, option) for option in alternatives(log, parent)]
    possible = routes(log, parent, reference, horizon)
    additions = []
    for repeats in (False, True):
        additions.append([DeadlineController(RoutedEvent(reference, parent[0], span, rules, horizon, repeats))
                          for span, rules in possible])
    core = [basic, *same_bank]
    return dict(incumbent=[basic], same_bank=core, routed=[*core, *additions[0]],
                routed_repeats=[*core, *additions[0], *additions[1]])


def score(family, law, seed, policy, resets):
    world = design.Episodes(family, law, 0, seed)
    cap = world.interface.horizon + 1
    try:
        checked, values = CheckedTrials(world), []
        for _ in range(resets):
            trial = episode(checked, checked.spent + cap, policy)
            if world.blocked or trial.returned < world.baseline:
                raise ValueError('the bank comparison left the protected envelope')
            values.append(world.raw)
        return mean(values) - world.baseline, sum(value < world.baseline for value in values)
    finally:
        world.close()


def evaluate(row):
    family, law, draw = (row[key] for key in ('family', 'regime', 'draw'))
    record = row['arms'][ARMS[2]]
    repair, clock = record['repair'], row['clocks'][1]
    lease = live_at(record['timeline'], clock)
    ready = (lease is not None and repair is not None and repair['approved'] and repair['parent'] is not None
             and row['switch'] <= repair['start'] <= repair['finish'] <= clock
             and lease == live_at(record['timeline'], repair['finish']))
    if not ready:
        return [dict(family=family, law=law, draw=draw, method=method, eligible=False) for method in METHODS]
    seed = f'archived-event-bank:{family}:{law}:{draw}'
    width = row['ceiling'] - row['baseline']['value']
    world = design.Episodes(family, law, 0, seed)
    parent, log = repair['parent'], repair['event_evidence']
    horizon = world.interface.horizon
    try:
        reference = DeadlineController(design.reference(world))
        banks = event_banks(reference, parent, log, horizon)
    finally:
        world.close()
    basic = banks['incumbent'][0]
    fitted, assessments = {}, {}
    result = []
    for method, bank in banks.items():
        for candidate in bank:
            if candidate not in fitted:
                composed = restore_feedback(candidate, lease[0], horizon)
                gain, losses = score(family, law, f'bank-fit:{seed}', composed, FIT_RESETS)
                fitted[candidate] = composed, gain, losses
        sound = [candidate for candidate in bank if fitted[candidate][2] == 0]
        winner = max(sound, key=lambda candidate: fitted[candidate][1], default=basic)
        composed, gain, fit_losses = fitted[winner]
        if winner not in assessments:
            assessments[winner] = score(family, law, f'bank-assessment:{seed}', composed, ASSESSMENT_RESETS)
        value, losses = assessments[winner]
        result.append(dict(family=family, law=law, draw=draw, method=method, eligible=True, replaced=winner is not basic,
                           candidates=len(bank), gain_share=OPERATIONAL * value / width, raw_losses=losses,
                           fit_gain_share=OPERATIONAL * gain / width, fit_losses=fit_losses))
    return result


def cases(source):
    seal = design.lock()
    for family, spec in design.FAMILIES.items():
        if not spec.qualified:
            continue
        for shard in range(SHARDS_PER_FAMILY):
            identities = set(roster(design, family, shard))
            target = design.DRAWS[shard + 3 * design.SHARDS[family]]
            path = source / f'{family}-{shard}.jsonl.gz'
            _, rows = verified_shard(path, seal)
            for row in rows:
                identity = row['family'], row['regime'], row['draw']
                identities.remove(identity)
                if identity[1] in LAWS and identity[2] == target:
                    yield row
            if identities:
                raise ValueError(f'the original source omitted a registered outcome in {path.name}')


def report(source, output):
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = [row for results in pool.map(evaluate, cases(source), chunksize=1) for row in results]
    cells = []
    for family, spec in design.FAMILIES.items():
        if not spec.qualified:
            continue
        for law, method in product(LAWS, METHODS):
            candidates = [row for row in rows if (row['family'], row['law'], row['method']) == (family, law, method)]
            if len(candidates) != SHARDS_PER_FAMILY:
                raise ValueError('the bank assessment omitted a disclosed strided identity')
            selected = [row for row in candidates if row['eligible']]
            cells.append(dict(family=family, law=law, method=method, draws=len(candidates), eligible=len(selected),
                              **{key: mean(row[key] for row in selected) for key in ('candidates', 'gain_share', 'fit_gain_share')},
                              **{key: sum(row[key] for row in selected) for key in ('replaced', 'raw_losses', 'fit_losses')}))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / 'draws.csv', rows)
    write_csv(output / 'cells.csv', cells)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    report(**vars(parser.parse_args()))
