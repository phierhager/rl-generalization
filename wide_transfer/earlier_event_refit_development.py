"""Look for earlier intervention opportunities the incumbent passed without acting."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from random import Random

from confirmatory.study import read_csv, read_json, write_csv
from wide_transfer import context_repair_panel as design
from wide_transfer.context_balanced_probes import protected_trial
from wide_transfer.context_repair import ARMS
from wide_transfer.context_repair_diagnostics import registered_cases
from wide_transfer.decision_history import estimate, history_role, probe_actions
from wide_transfer.earlier_decision_refit_development import DISCOVERY, LAW, TEST_RESETS, study
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.transport_learner import CheckedTrials


OFFSET_GROUP, FIRST_SHARD, PER_GROUP = (29, 31, 34, 35, 36, 37, 38, 39, 40, 41, 42), 20, 8


@dataclass(frozen=True)
class Context:
    learned: object
    reference: object
    seen: frozenset


class EarlierEvents:
    def __init__(self, original, reference, actions):
        self.original, self.reference, self.actions = original, reference, actions
        self.representation, self.fallback, self.guards, self.table = self, original.fallback, {}, {}

    def start(self, observation):
        return Context(self.original.representation.start(observation), self.reference.representation.start(observation), frozenset())

    def opportunity(self, state, remaining):
        policy = state.learned
        if (remaining <= 1 or policy.enacted or not policy.history or policy.history[-1] == policy.observation
                or self.original.base.decision(policy) is not None):
            return None
        earlier = self.original.action(policy, remaining)
        if earlier == self.reference.action(state.reference, remaining):
            event = policy.history[-1], policy.observation, earlier
            return event if event not in state.seen else None

    def action(self, state, remaining, abort=False):
        if abort:
            return self.fallback
        event = self.opportunity(state, remaining)
        command = self.replacement(event)
        return self.original.action(state.learned, remaining) if command is None else command

    def replacement(self, event):
        return self.actions.get(event)

    def advance(self, state, action, observation):
        event = self.opportunity(state, self.original.base.horizon - state.learned.age)
        seen = state.seen | {event} if event is not None else state.seen
        return Context(self.original.representation.advance(state.learned, action, observation),
                       self.reference.representation.advance(state.reference, action, observation), seen)


class EventProbe(EarlierEvents):
    def __init__(self, original, reference, selected, draw):
        super().__init__(original, reference, {})
        self.selected, self.draw = selected, draw
        self.reached, self.chosen = False, None

    def replacement(self, event):
        if event == self.selected:
            self.reached = True
            self.chosen = self.draw()
            return self.chosen


def event_role(policy, context, action, evidence):
    if isinstance(policy.base, EarlierEvents):
        earlier = policy.base
        state = context.learned
        event = earlier.opportunity(context, earlier.original.base.horizon - state.age)
        if earlier.replacement(event) == action:
            return event, action, evidence, state.last_command
        return history_role(earlier.original, state, action, evidence)
    return history_role(policy, context, action, evidence)


def candidate_events(world, checked, earlier):
    observations = defaultdict(list)
    cap = world.interface.horizon + 1
    for _ in range(DISCOVERY):
        path = protected_trial(checked, DeadlineController(earlier), world.baseline, checked.spent + cap)
        state = earlier.start(path.observation)
        for remaining, action, outcome in path.trace:
            event = earlier.opportunity(state, remaining)
            if event is not None:
                observations[event].append(remaining)
            state = earlier.advance(state, action, outcome.observation)
    recurring = [event for event, times in observations.items() if len(times) >= 4 and len(set(times)) > 1]
    return sorted(recurring, key=lambda event: (-len(observations[event]), -max(observations[event]), event))[:2]


def fit_events(world, reference, original, seed):
    earlier = EarlierEvents(original, reference, {})
    checked, cap = CheckedTrials(world), world.interface.horizon + 1
    targets = candidate_events(world, checked, earlier)
    rng, chosen = Random(f'earlier-events:{seed}'), {}
    for event in targets:
        commands = tuple(command for command in probe_actions(world.interface) if command != event[-1])
        folds, records = ([], []), []

        def draw():
            available = folds[fold]
            if not available:
                available.extend(commands)
                rng.shuffle(available)
            return available.pop()

        for trial in range(TEST_RESETS):
            fold = trial % 2
            probe = EventProbe(original, reference, event, draw)
            protected_trial(checked, DeadlineController(probe), world.baseline, checked.spent + cap)
            if probe.reached:
                records.append((event, probe.chosen, world.raw, fold))
        _, accepted = estimate(records, lambda x: x, world.baseline)
        chosen.update(accepted)
    return DeadlineController(EarlierEvents(original, reference, chosen)), len(chosen), checked.spent


def examine(work):
    family, shard, source, chosen = work
    return [item for row in registered_cases(design, ARMS, family, shard, source)
            if row['regime'] == LAW and row['draw'] in chosen
            for item in study(row, chosen[row['draw']], make_patch=fit_events, role_key=event_role,
                              study_name='earlier-event-refit')]


def report(cache, diagnostic, output, workers):
    cache = read_json(cache)
    groups, choices = defaultdict(list), defaultdict(dict)
    relative = {draw: offset for offset, draw in enumerate(design.DRAWS)}
    for row in read_csv(diagnostic):
        if row['law'] == LAW and row['arm'] == ARMS[-1] and row['active'] == row['recertified'] == 'True':
            family, draw = row['family'], int(row['draw'])
            offset, shard = divmod(relative[draw], design.SHARDS[family])
            if offset in OFFSET_GROUP and shard >= FIRST_SHARD:
                groups[family, row['fitted_both'] == 'True'].append((shard, draw))
    for (family, both), available in sorted(groups.items()):
        for shard, draw in Random(f'earlier-event-subset:{family}:{both}').sample(sorted(available), PER_GROUP):
            choices[family, shard][draw] = both
    tasks = [(family, shard, cache[f'context-repair-shard-{family}-{shard}'], chosen)
             for (family, shard), chosen in sorted(choices.items())]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = [item for batch in pool.map(examine, tasks, chunksize=1) for item in batch]
    if len(rows) != 3 * 2 * PER_GROUP * 2:
        raise ValueError('the earlier-event comparison changed the diagnostic roster')
    write_csv(output, rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', required=True, type=Path)
    parser.add_argument('--diagnostic', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--workers', default=2, type=int)
    report(**vars(parser.parse_args()))
