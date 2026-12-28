"""Evaluate reusable command assignments discovered through a public start event."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import event_feedback_composition_development as prior


MAX_BANK, SCREEN = 4, 4


class Coherent(prior.replay.EventPreview):
    def __init__(self, reference, trigger, eligible, commands, seed):
        super().__init__(reference, trigger, None)
        self.eligible, self.commands, self.stream = eligible, commands, Random(seed)

    def start(self, reading):
        self.assignments = {}
        return super().start(reading)

    def action(self, live, remaining, abort=False):
        state, _, began, _ = live
        if abort or began is None or state[1] not in self.eligible:
            return self.reference.action(state[0][1], remaining, abort)
        word = state[1]
        if word not in self.assignments:
            self.assignments[word] = self.stream.choice(self.commands)
        return self.assignments[word]


def scout_contexts(samples, trigger, commands, idle, floor):
    sequences = []
    for trace, raw in samples:
        words, actions = prior.trajectory.path(trace)
        start = prior.replay.first(trigger, words)
        if start is not None and start < len(actions):
            sequences.append((words[start:], actions[start:], raw - floor))
    return prior.eligible_states(sequences, commands, idle)


def choose(trials, reference, trigger, candidates, seed):
    ranked = sorted(candidates, key=lambda table: (-candidates[table], -len(table), table))[:MAX_BANK]
    policies = [(((prior.TAG, 'coherent_state', (trigger, table)), ()),) for table in ranked]
    actors = [prior.restore(reference, trials.span - 1, policy, evidence=True) for policy in policies]
    scores = [[] for _ in actors]
    order = list(range(len(actors))) * SCREEN
    Random(seed).shuffle(order)
    for index in order:
        item = trials.sample(actors[index], 'coherent_event_screen')
        if item is None:
            return (), len(policies)
        scores[index].append(item[1])
    if not scores:
        return (), 0
    best = max(range(len(scores)), key=lambda index: mean(scores[index]))
    return (policies[best] if mean(scores[best]) > trials.floor else ()), len(policies)


def learn(trials, reference, trigger, scouts, commands, idle, seed):
    eligible = scout_contexts(scouts, trigger, commands, idle, trials.floor)
    actor = Coherent(reference, trigger, eligible, tuple(action for action in commands if action != idle), seed)
    wrapped = prior.trajectory.DeadlineController(actor)
    cohort, winning = [], {}
    for _ in range(max(0, trials.available() - MAX_BANK * SCREEN)):
        sample = trials.sample(wrapped, 'coherent_event_discovery')
        if sample is None:
            break
        cohort.append(sample)
        if sample[1] > trials.floor and actor.assignments:
            table = tuple(sorted(actor.assignments.items()))
            winning[table] = max(sample[1], winning.get(table, 0.))
    plan, screened = choose(trials, reference, trigger, winning, seed)
    return plan, cohort, dict(eligible=len(eligible), winning_tables=len(winning), nominations=screened)


def compare(identity):
    family, law, draw = identity
    panel = prior.external if family == prior.ALLOCATION else prior.event.panel(True)
    seed = f'disclosed-coherent-event-composition:{family}:{draw}'
    trajectories, protected = prior.trajectory, prior.protected
    world = panel.Episodes(family, law, 0, f'{seed}:train')
    try:
        cap, reference = world.pressure_capability(), panel.reference(world)
        commands = tuple(command for command in cap.allowed_commands if command != reference.fallback)
        trials = trajectories.evidence.Trials(world, cap, protected.FIT_BUDGET, world.baseline, lambda _: world.raw)
        baseline, scouts, gather = [], [], trials.gather

        def capture(actor, count, label):
            batch = gather(actor, count, label)
            if label == 'preview_reference':
                baseline.extend(trajectories.path(trial) for trial, _ in batch)
            if label == 'preview_unstructured':
                scouts.extend(batch)
            return batch

        cohort, plans = [], {}
        counts = dict(eligible=0, winning_tables=0, nominations=0)
        with patch.object(world, 'discovery_scope', True), patch.object(trials, 'gather', capture):
            trigger, _ = prior.acquisition.search(trials, reference, cap, seed, ranked=True, reference_context=True)
            if trigger and trials.clean:
                idle = baseline[0][1][0]
                table, cohort, counts = learn(trials, reference, trigger, scouts, commands, idle, seed)
                if table:
                    plans['coherent_state_feedback'] = table
                waiting = Counter()
                for words, _ in baseline:
                    start = prior.replay.first(trigger, words)
                    if start is not None:
                        waiting.update(words[1:start])
                omit = waiting.most_common(1)[0][0] if waiting else None
                bank = prior.replay.fit_bank(cohort, trigger, omit, world.baseline)
                if bank and trials.clean:
                    plans['literal_continuation'] = (((prior.replay.TAG, True, (trigger, omit, bank)), ()),)
        cost = world.spent
        if cost != sum(item[2] for item in trials.receipts):
            raise ValueError('charge both coherent assignment and candidate screening resets')
    finally:
        world.close()

    pressure, pressure_cost = None, 0
    if plans:
        with patch.object(protected, 'design', panel):
            pressure, pressure_cost, _ = protected.sentinel(family, law, seed, cost)
    rows = []
    for arm in ('literal_continuation', 'coherent_state_feedback'):
        rules = plans.get(arm, ()) if pressure is None else ()
        with patch.object(protected.audit, 'restore', prior.restore):
            result = protected.audit.admit_and_assess(panel, family, law, seed, rules, cost + pressure_cost)
        audit = result.pop('audit')
        result.pop('mode')
        rows.append(dict(family=family, law=law, draw=draw, arm=arm, samples=len(cohort), pressure=pressure,
                         found=trigger is not None, proposed=arm in plans, admission=audit['status'], **counts, **result))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--first-draw', type=int, required=True)
    parser.add_argument('--draws', type=int, default=8)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--extended', action='store_true')
    args = parser.parse_args()
    laws = ('stationary', 'objective', 'observation', 'actions')
    if args.extended:
        laws += ('dynamics', 'aliased', 'misdirected')
    cases = product((prior.ALLOCATION, prior.INVESTMENT), laws,
                    range(args.first_draw, args.first_draw + args.draws))
    with ProcessPoolExecutor(max_workers=4) as pool:
        write_csv(args.output, [row for batch in pool.map(compare, cases) for row in batch])
