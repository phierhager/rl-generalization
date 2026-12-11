"""Discover a decision cue and relevant public history in protected replays."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer import protected_prefix_panel as design
from wide_transfer.delayed_reading_development import (
    LAWS, MEMORY, PULSES, SHARDS, Episodes, assess, history_scope, hold_reference,
)
from wide_transfer.disagreement_event_development import audit_policy, event_policy
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.feedback_composition import DISCOVERY, MAX_COMMANDS, MIN_GAIN, cutoff, resolved, trace_record
from wide_transfer.feedback_cue_ranking import observed_entries
from wide_transfer.monitored_composition_evaluation import live_at
from wide_transfer.monitored_stage_counts import verified_shard
from wide_transfer.protected_prefix_study import roster
from wide_transfer.protected_prefix_transfer import ARMS
from wide_transfer.relative_monitor_transfer import checked_return
from wide_transfer.transport_learner import CheckedTrials


METHODS = ('current_observation', 'shuffled_history', 'observed_history')
MAX_CUES, ROUNDS, MAX_RESPONSES = 4, 10, 2


@dataclass(frozen=True)
class Context:
    base: object
    age: int
    observation: int
    history: tuple
    enacted: frozenset
    last_command: int | None


class ResponsePolicy:
    """Use the incumbent until an observed entry supplies a fitted decision."""

    def __init__(self, base, horizon, start, rules):
        self.base, self.horizon, self.first, self.rules = base, horizon, start, rules
        self.fallback, self.representation = base.fallback, self
        self.guards, self.table = {}, {}

    def start(self, observation):
        return Context(self.base.representation.start(observation), 0, observation, (), frozenset(), None)

    def available(self, context):
        return (self.first <= context.age < self.horizon - 1 and bool(context.history)
                and context.observation != context.history[-1] and resolved(self.base, context.base, context.age))

    def decision(self, context):
        rule = self.rules.get(context.observation)
        if rule is None or not self.available(context) or len(context.enacted) >= MAX_RESPONSES:
            return None
        feature, commands = rule
        key = context.observation, feature(context.history)
        command = commands.get(key[1])
        if key not in context.enacted and command is not None:
            return key, command
        return None

    def action(self, context, remaining, abort=False):
        if abort:
            return self.fallback
        decision = self.decision(context)
        return self.base.action(context.base, remaining) if decision is None else decision[1]

    def advance(self, context, command, observation):
        decision = self.decision(context)
        changed = decision is not None and command == decision[1]
        return Context(self.base.representation.advance(context.base, command, observation), context.age + 1,
                       observation, (*context.history, context.observation)[-MEMORY:],
                       context.enacted | {decision[0]} if changed else context.enacted,
                       command if changed else context.last_command)


def no_memory(_history):
    return None


def history_role(proposal, context, action, evidence):
    decision = proposal.base.decision(context)
    if decision is not None and decision[1] == action:
        return decision[0], action, evidence, context.last_command
    return None


def earlier(history, lag):
    return history[-lag] if len(history) >= lag else None


def uncommon(history, frequencies):
    return min(history, key=lambda token: (frequencies[token], token)) if history else None


def first_history(policy, trial, cue):
    context = policy.start(trial.observation)
    for _, action, outcome in trial.trace:
        if context.observation == cue and policy.available(context):
            return context.history
        context = policy.advance(context, action, outcome.observation)
    return None


def collect(world, base, start, seed, score):
    checked, horizon, floor = CheckedTrials(world), world.interface.horizon, world.baseline
    initial = tuple(trace_record(*checked_return(checked, base, floor, score, True)) for _ in range(DISCOVERY))
    counts, rank = observed_entries(initial, base, start)
    cues = tuple(cue for cue in rank if counts[cue] >= 3)[:MAX_CUES]
    frequencies = Counter(token for observation, trace, _ in initial for token in (observation, *(step[2][0] for step in trace)))
    actions = (None, *sorted(set(world.interface.protected) - {world.interface.fallback})[:MAX_COMMANDS])
    encoded = {}
    for cue, action in product(cues, actions):
        rules = {} if action is None else {cue: (no_memory, {None: action})}
        encoded[cue, action] = ResponsePolicy(base, horizon, start, rules)
    records, attempts = defaultdict(list), Counter()
    rng = Random(f'observed-history:{seed}')
    cells = list(encoded)
    for round_index in range(ROUNDS):
        rng.shuffle(cells)
        for cue, action in cells:
            policy = encoded[cue, action]
            trial, value = checked_return(checked, DeadlineController(policy), floor, score, True)
            history = first_history(policy, trial, cue)
            attempts[cue] += 1
            if history is not None:
                records[cue].append((history, action, value, round_index % 2))
    return records, attempts, frequencies, world.spent


def estimate(records, feature, floor):
    groups = defaultdict(lambda: defaultdict(lambda: ([], [])))
    for history, action, gain, fold in records:
        groups[feature(history)][action][fold].append(gain)
    value, commands = 0., {}
    for role, by_action in groups.items():
        baseline = by_action.get(None, ((), ()))
        if min(map(len, baseline)) < 2:
            continue
        gains = {}
        for action, samples in by_action.items():
            if action is None or min(map(len, samples)) < 2 or min(map(min, samples)) < floor:
                continue
            gain = min(mean(left) - mean(right) for left, right in zip(samples, baseline, strict=True))
            if gain > MIN_GAIN:
                gains[action] = gain
        if gains:
            action = max(sorted(gains), key=gains.get)
            commands[role] = action
            value += gains[action] * sum(sum(map(len, samples)) for samples in by_action.values())
    return value, commands


def shuffle(records, rng):
    output = []
    for fold in (0, 1):
        group = [row for row in records if row[3] == fold]
        histories = [row[0] for row in group]
        rng.shuffle(histories)
        output.extend((history, *row[1:]) for history, row in zip(histories, group, strict=True))
    return output


def fit(records, counts, frequencies, floor, seed, method):
    features = [('current', no_memory)]
    if method != METHODS[0]:
        features.extend((f'lag_{lag}', partial(earlier, lag=lag)) for lag in range(1, MEMORY + 1))
        features.append(('uncommon', partial(uncommon, frequencies=frequencies)))
    candidates = []
    rng = Random(f'observed-history-shuffle:{seed}')
    for cue, samples in records.items():
        if method == METHODS[1]:
            samples = shuffle(samples, rng)
        scored = []
        for name, feature in features:
            value, commands = estimate(samples, feature, floor)
            if commands:
                scored.append((value / counts[cue], name, feature, commands))
        if scored:
            value, name, feature, commands = max(scored, key=lambda item: item[0])
            candidates.append((value, cue, name, feature, commands))
    best = sorted(candidates, key=lambda item: (-item[0], item[1]))[:MAX_CUES // 2]
    return ({cue: (feature, commands) for _, cue, _, feature, commands in best},
            tuple((cue, name, len(commands)) for _, cue, name, _, commands in best))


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
