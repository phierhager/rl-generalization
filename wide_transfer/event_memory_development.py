"""Compare observation steps and event histories when a public warning arrives earlier."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import partial
from itertools import groupby
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer import history_repair_panel as design
from wide_transfer.anticipatory_probe_development import SHARDS
from wide_transfer.context_balanced_probes import DISCOVERY_RESETS, ROUNDS, Assignment, cue_feature, protected_trial
from wide_transfer.decision_history import METHODS, discover, earlier, estimate, history_role, no_memory, probe_actions
from wide_transfer.disagreement_event_development import audit_policy
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.event_timed_repair import compile_program
from wide_transfer.feedback_composition import cutoff, restore_trial, trace_record
from wide_transfer.history_qualification import history_scope
from wide_transfer.history_repair_study import tuples
from wide_transfer.history_repair_tasks import command_for
from wide_transfer.monitored_composition_evaluation import live_at
from wide_transfer.monitored_stage_counts import verified_shard
from wide_transfer.protected_prefix_study import roster
from wide_transfer.repeated_response import RepeatedResponsePolicy
from wide_transfer.repeated_response_development import ASSESSMENTS, assess
from wide_transfer.transport_learner import CheckedTrials


MODES = ('three_steps', 'six_steps', 'three_events')
SHIFT, LAW = 3, 'dynamics'


class SignalEpisodes(design.Episodes):
    """Shift the public warning within the current inter-response interval."""

    def __init__(self, family, law, switch, seed, *, extended):
        super().__init__(family, law, switch, seed)
        self.extended = extended
        self.lags = []

    def reset(self):
        initial = super().reset()
        if self.extended:
            previous = self.task.slots[1]
            pulses = {}
            for age, (_, direction, lag) in self.task.responses.items():
                first = max(previous + 1, age - lag - SHIFT)
                time = next(t for t in range(first, age) if t != self.task.arrival)
                pulses[time] = self.task.pulse_tokens[direction]
                self.lags.append(age - time)
                previous = age
            self.task.pulses = pulses
        else:
            self.lags.extend(lag for _, _, lag in self.task.responses.values())
        return initial


class History(RepeatedResponsePolicy):
    def advance(self, context, action, observation):
        state = super().advance(context, action, observation)
        return replace(state, history=(*context.history, context.observation))


class Probe(History):
    def __init__(self, base, horizon, start, cue, draw):
        super().__init__(base, horizon, start, {})
        self.cue, self.draw = cue, draw
        self.history = self.command = None

    def action(self, context, remaining, abort=False):
        if abort:
            return self.fallback
        if self.history is None and context.observation == self.cue and self.available(context):
            self.history = context.history
            self.command = self.draw(context.history)
            if self.command is not None:
                return self.command
        return self.base.action(context.base, remaining)


def readings(history, mode):
    if mode == MODES[-1]:
        return tuple(token for token, _run in groupby(history))[-3:]
    width = 3 if mode == MODES[0] else 6
    return history[-width:]


def antecedents(passive, base, horizon, start, cues, mode):
    events = defaultdict(list)
    observer = History(base, horizon, start, {})
    for saved in passive:
        trial = restore_trial(saved)
        state = observer.start(trial.observation)
        for _, command, outcome in trial.trace:
            if start <= state.age < horizon - 1 and state.history:
                cue = state.observation if observer.available(state) else None
                events[cue].append(set(readings(state.history, mode)))
            state = observer.advance(state, command, outcome.observation)
    result = {}
    for cue in cues:
        positive = events[cue]
        negative = [history for other, visits in events.items() if other != cue for history in visits]
        hit = Counter(token for history in positive for token in history)
        miss = Counter(token for history in negative for token in history)
        values = {}
        for token, count in hit.items():
            rate = (count + .5) / (len(positive) + 1)
            background = (miss[token] + .5) / (len(negative) + 1)
            if count >= 3 and rate >= 2.5 * background:
                values[token] = rate - background
        result[cue] = frozenset(sorted(values, key=lambda token: (-values[token], token))[:2])
    return result


class ExtendedAllocation(Assignment):
    def draw(self, cue, assigned, fold, history):
        return super().draw(cue, assigned, fold, readings(history, MODES[1]))


def sample(world, base, start, cues, signals, seed):
    checked = CheckedTrials(world)
    horizon, floor = checked.interface.horizon, checked.interface.fixed_retreat
    commands = probe_actions(checked.interface)
    limit = len(cues) * len(commands) * ROUNDS * (horizon + 1)
    assignment = ExtendedAllocation(cues, commands, signals, seed, True)
    logs, counts = defaultdict(list), Counter()
    for cue, assigned, fold in assignment.schedule(ROUNDS):
        draw = partial(assignment.draw, cue, assigned, fold)
        probe = Probe(base, horizon, start, cue, draw)
        protected_trial(checked, DeadlineController(probe), floor, limit)
        counts[cue] += 1
        if probe.history is not None:
            logs[cue].append((probe.history, probe.command, world.raw, fold))
    if world.blocked:
        raise ValueError('a delayed readout probe exceeded the protected command catalogue')
    return logs, counts, world.spent


def transformed_feature(history, mode, feature):
    return feature(readings(history, mode))


def fit(records, counts, signals, floor, mode):
    candidates = []
    for cue, rows in records.items():
        width = 6 if mode == MODES[1] else 3
        features = (no_memory, partial(cue_feature, tokens=signals[cue]),
                    *(partial(earlier, lag=lag) for lag in range(1, width + 1)))
        scored = []
        for feature in features:
            rule = partial(transformed_feature, mode=mode, feature=feature)
            value, commands = estimate(rows, rule, floor)
            if commands:
                scored.append((value / counts[cue], cue, rule, commands))
        if scored:
            candidates.append(max(scored, key=lambda row: row[0]))
    return {cue: (rule, commands) for _, cue, rule, commands in sorted(candidates, key=lambda item: (-item[0], item[1]))[:2]}


def evaluate(source):
    family, draw = source['family'], source['draw']
    ledger = source['arms'][METHODS[-1]]
    repair, clock = ledger['repair'], source['clocks'][-1]
    if not (repair and repair['parent'] and repair['approved'] and source['switch'] <= repair['start'] <= repair['finish'] <= clock
            and live_at(ledger['timeline'], clock) == live_at(ledger['timeline'], repair['finish'])):
        return []
    parent = tuples(repair['parent'])
    seed = f'event-memory:{family}:{draw}'
    width = source['ceiling'] - source['baseline']['value']
    rows = []
    for extended in (False, True):
        make = partial(SignalEpisodes, extended=extended)
        world = make(family, LAW, 0, f'discover:{seed}')
        try:
            horizon, floor = world.interface.horizon, world.baseline
            reference = DeadlineController(design.reference(world))
            base = compile_program(reference, parent, horizon)
            start = cutoff(parent)
            checked = CheckedTrials(world)
            discovery = []
            for _ in range(DISCOVERY_RESETS):
                trial = protected_trial(checked, base, floor, DISCOVERY_RESETS * (horizon + 1))
                discovery.append(trace_record(trial, world.raw))
            cues, _ = discover(discovery, base, start, 2)
            signals = {mode: antecedents(discovery, base, horizon, start, cues, mode) for mode in MODES}
            discovery_cost = world.spent
        finally:
            world.close()
        world = make(family, LAW, 0, f'fit:{seed}')
        try:
            records, counts, charge = sample(world, base, start, cues, signals[MODES[1]], seed)
            longer_lags = sum(lag > 3 for lag in world.lags)
            all_lags = len(world.lags)
            ready = world.task.ready_token
            required = {pulse: command_for(index) for index, pulse in enumerate(world.task.pulse_tokens)}
        finally:
            world.close()
        scope = partial(history_scope, role_key=history_role)
        for mode in MODES:
            rules = fit(records, counts, signals[mode], floor, mode)
            found = set()
            if ready in rules:
                feature, commands = rules[ready]
                for history, _, _, _ in records.get(ready, ()):
                    pulse = cue_feature(history, required)
                    if pulse is not None and commands.get(feature(history)) == required[pulse]:
                        found.add(pulse)
            policy = DeadlineController(History(base, horizon, start, rules))
            audit = make(family, LAW, 0, f'audit:{seed}')
            try:
                guarded, approved, _, audit_charge, audit_losses = audit_policy(audit, reference, policy, seed, scope)
            finally:
                audit.close()
            gain, losses, third = assess(family, LAW, f'assess:{seed}', guarded, True, width, make=make)
            rows.append(dict(family=family, draw=draw, extended=extended, mode=mode, reported_both=found == set(required),
                             fit_interactions=discovery_cost + charge, longer_lags=longer_lags, all_lags=all_lags,
                             audit_interactions=audit_charge, audit_losses=audit_losses, approved=approved,
                             released_gain=gain if approved else 0., released_losses=losses if approved else 0,
                             three_responses=third if approved else 0))
    return rows


def cases(source):
    lock = design.lock()
    for family, spec in design.FAMILIES.items():
        if not spec.qualified:
            continue
        for shard in range(SHARDS):
            target = design.DRAWS[shard + 40 * design.SHARDS[family]]
            expected = set(roster(design, family, shard))
            _, rows = verified_shard(source / f'{family}-{shard}.jsonl.gz', lock)
            for row in rows:
                identity = row['family'], row['regime'], row['draw']
                expected.remove(identity)
                if identity[1:] == (LAW, target):
                    yield row
            if expected:
                raise ValueError('a disclosed source shard omitted original outcomes')


def report(source, output):
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows = [row for batch in pool.map(evaluate, cases(source)) for row in batch]
    cells = []
    for family, extended, mode in sorted({(row['family'], row['extended'], row['mode']) for row in rows}):
        group = [row for row in rows if (row['family'], row['extended'], row['mode']) == (family, extended, mode)]
        cells.append(dict(family=family, extended=extended, mode=mode, draws=len(group),
                          approvals=sum(row['approved'] for row in group),
                          both_directions=sum(row['reported_both'] for row in group),
                          lags_beyond_three=sum(row['longer_lags'] for row in group),
                          lags=sum(row['all_lags'] for row in group),
                          fresh_released=ASSESSMENTS * sum(row['approved'] for row in group),
                          raw_losses=sum(row['released_losses'] for row in group),
                          audit_losses=sum(row['audit_losses'] for row in group),
                          released_gain=mean(row['released_gain'] for row in group)))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / 'draws.csv', rows)
    write_csv(output / 'cells.csv', cells)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    report(**vars(parser.parse_args()))
