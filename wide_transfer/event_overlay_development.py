"""Probe one additional event decision and compose supported extensions."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer import protected_prefix_panel as design
from wide_transfer.core import episode
from wide_transfer.decision_switch_audit import changed_decision
from wide_transfer.disagreement_event_development import assess, audit_policy, event_policy, restore_feedback
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.event_bank_quality_development import routes, score
from wide_transfer.event_logging_cover import command_signature
from wide_transfer.event_timed_repair import EVENT, EventDecision
from wide_transfer.monitored_composition_evaluation import live_at
from wide_transfer.monitored_stage_counts import verified_shard
from wide_transfer.protected_prefix_study import roster
from wide_transfer.protected_prefix_transfer import ARMS
from wide_transfer.transport_learner import CheckedTrials


SHARDS, FIT_TRIALS, CHECK_RESETS = 18, 48, 48
LAWS = ('dynamics', 'misdirected')
METHODS = ('incumbent', 'single_extension', 'composed_extensions')


class EventOverlay(EventDecision):
    """Follow the original event policy except at an additional observed trigger."""

    def __init__(self, reference, parent, rules, horizon):
        super().__init__(reference, *parent, horizon)
        self.rules = dict(rules)

    def extension(self, context, remaining):
        if (context.used or not self.first <= context.age <= self.last or context.previous is None
                or context.previous == context.observation):
            return None
        action = self.rules.get(('enter', context.observation))
        if action is None:
            action = self.rules.get(('leave', context.previous))
        if action in context.deviations or action == self.reference.action(context.reference, remaining):
            return None
        return action

    def matches(self, context):
        return super().matches(context) or self.extension(context, self.horizon - context.age) is not None

    def replacement(self, context, remaining):
        if super().matches(context):
            return super().replacement(context, remaining)
        return self.extension(context, remaining)


def options(reference, old, parent, program, event, horizon):
    """Keep trial slots for additions that change an observed command history."""
    prior = tuple(parent[1][-2:])
    paths = [path for path in event['paths'] if path]
    seen = [command_signature(old, path, horizon) for path in paths]
    ranked = []
    variants = routes(event, parent, reference, horizon)
    for _, rule in variants:
        if len(rule) != 1 or rule[0][0] == prior:
            continue
        proposed = DeadlineController(EventOverlay(reference, parent, rule, horizon))
        candidate = restore_feedback(proposed, program, horizon)
        locations = frozenset(index for index, (path, baseline) in enumerate(zip(paths, seen, strict=True))
                              if command_signature(candidate, path, horizon) != baseline)
        if locations:
            ranked.append((rule[0], candidate, locations))
    ranked.sort(key=lambda option: len(option[2]), reverse=True)
    return ranked[:6]


def fit_extensions(world, reference, old, parent, proposal, event, seed):
    horizon = world.interface.horizon
    choices = options(reference, old, parent, proposal, event, horizon)
    if not choices:
        return (), (), 0, 0
    counts = [0] * len(choices)
    samples = [([], []) for _ in choices]
    rejected = set()
    random = Random(f'event-extension:{seed}')
    checked = CheckedTrials(world)
    for _ in range(FIT_TRIALS):
        indices = [index for index in range(len(choices)) if index not in rejected]
        if not indices:
            break
        index = min(indices, key=lambda item: (sum(map(len, samples[item])), counts[item], item))
        chosen = random.getrandbits(1)
        variant = choices[index][1]
        controllers = old, variant
        trial = episode(checked, checked.spent + horizon + 1, controllers[chosen])
        if world.blocked or trial.returned < world.baseline:
            raise ValueError('an event intervention escaped protected exploration')
        counts[index] += 1
        if chosen and world.raw < world.baseline:
            rejected.add(index)
        if changed_decision(trial, controllers[1 - chosen]):
            samples[index][chosen].append(world.raw)

    supported = []
    for index, (baseline, alternative) in enumerate(samples):
        if min(len(baseline), len(alternative)) < 2 or index in rejected:
            continue
        mass = (len(baseline) + len(alternative)) / counts[index]
        gain = mass * (mean(alternative) - mean(baseline))
        if gain >= .015:
            supported.append((gain, *choices[index]))
    supported.sort(key=lambda fit: fit[0], reverse=True)
    return tuple(supported), choices, sum(counts), len(rejected)


def evaluate(row):
    family, law, draw = row['family'], row['regime'], row['draw']
    record = row['arms'][ARMS[2]]
    repair, clock = record['repair'], row['clocks'][1]
    lease = live_at(record['timeline'], clock)
    if not (lease is not None and repair is not None and repair['approved'] and repair['parent'] is not None
            and row['switch'] <= repair['start'] <= repair['finish'] <= clock
            and lease == live_at(record['timeline'], repair['finish'])):
        return [dict(family=family, law=law, draw=draw, method=method, eligible=False) for method in METHODS]
    seed = f'archived-event-extension:{family}:{law}:{draw}'
    width = row['ceiling'] - row['baseline']['value']
    world = design.Episodes(family, law, 0, f'extension-fit:{seed}')
    horizon = world.interface.horizon
    parent, program, event = repair['parent'], lease[0], repair['event_evidence']
    try:
        reference = DeadlineController(design.reference(world))
        old = restore_feedback(event_policy(reference, parent, horizon, None), program, horizon)
        supported, options_fit, trials, rejected = (), (), 0, 0
        if parent[1] is not None and parent[1][0] == EVENT and event is not None:
            supported, options_fit, trials, rejected = fit_extensions(world, reference, old, parent, program, event, seed)
        spent = world.spent
    finally:
        world.close()

    selection = [(), (), ()]
    if supported:
        _, first_rule, _, matched = supported[0]
        selection[1] = selection[2] = (first_rule,)
        for _, later_rule, _, paths in supported[1:]:
            if later_rule[0] != first_rule[0] and not (paths & matched):
                selection[2] += (later_rule,)
                break
    assessed = {}
    original_gain, _ = score(family, law, f'extension-independent:{seed}', old, CHECK_RESETS)
    for rules in dict.fromkeys(selection):
        candidate = old
        if rules:
            overlay = DeadlineController(EventOverlay(reference, parent, rules, horizon))
            candidate = restore_feedback(overlay, program, horizon)
        probe = design.Episodes(family, law, 0, f'extension-audit:{seed}')
        try:
            guarded, approved, _, cost, losses = audit_policy(probe, reference, candidate, seed)
        finally:
            probe.close()
        value, raw_losses = assess(family, law, seed, guarded, width)
        return_gain, _ = score(family, law, f'extension-independent:{seed}', candidate, CHECK_RESETS)
        assessed[rules] = dict(approved=approved, rules=len(rules), released_gain=value if approved else 0.,
                               released_losses=raw_losses if approved else 0, audit_losses=losses,
                               audit_interactions=cost, independent_effect=return_gain - original_gain)
    return [dict(family=family, law=law, draw=draw, method=method, eligible=True, proposals=len(options_fit),
                 screen_trials=trials, screen_interactions=spent, rejected_proposals=rejected, **assessed[rules])
            for method, rules in zip(METHODS, selection, strict=True)]


def cases(source):
    lock = design.lock()
    for family, spec in design.FAMILIES.items():
        if not spec.qualified:
            continue
        for index in range(SHARDS):
            expected = set(roster(design, family, index))
            target = design.DRAWS[index + 7 * design.SHARDS[family]]
            archive = source / f'{family}-{index}.jsonl.gz'
            _, rows = verified_shard(archive, lock)
            for row in rows:
                identity = row['family'], row['regime'], row['draw']
                expected.remove(identity)
                if identity[1] in LAWS and identity[2] == target:
                    yield row
            if expected:
                raise ValueError(f'the archive omitted registered cases in {archive.name}')


def report(source, output):
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = [row for group in pool.map(evaluate, cases(source), chunksize=1) for row in group]
    cells = []
    for family, spec in design.FAMILIES.items():
        if not spec.qualified:
            continue
        for law, method in product(LAWS, METHODS):
            group = [row for row in rows if (row['family'], row['law'], row['method']) == (family, law, method)]
            if len(group) != SHARDS:
                raise ValueError('the overlay comparison omitted an archived identity')
            selected = [row for row in group if row['eligible']]
            cells.append(dict(family=family, law=law, method=method, draws=len(group), eligible=len(selected),
                              changed=sum(row['rules'] > 0 for row in selected), composed=sum(row['rules'] == 2 for row in selected),
                              **{key: mean(row[key] for row in selected)
                                 for key in ('released_gain', 'independent_effect', 'screen_interactions', 'audit_interactions')},
                              **{key: sum(row[key] for row in selected)
                                 for key in ('approved', 'released_losses', 'audit_losses', 'rejected_proposals')}))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / 'draws.csv', rows)
    write_csv(output / 'cells.csv', cells)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    report(**vars(parser.parse_args()))
