"""Compare literal continuation with reselecting an action at each public state."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from statistics import mean
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import action_specific_event_development as acquisition
from wide_transfer import event_preview_replay_development as replay
from wide_transfer import randomized_return_rules as rules
from wide_transfer import variable_history_transfer_external as external


event, trajectory, protected = replay.event, replay.trial, replay.protected
ALLOCATION, INVESTMENT = external.tasks.INTERVALS, event.design.tasks.FLOW
TAG = 'checked_event_feedback'
MIN_SUPPORT, EFFECT_GAP = 6, .45


class Feedback(event.EventPulse):
    def __init__(self, reference, trigger, table, *, evidence):
        super().__init__(reference, trigger, None)
        self.table, self.evidence = table, evidence

    def action(self, state, remaining, abort=False):
        base, current, _, _, opened = state
        if opened and not abort and current in self.table:
            return self.table[current]
        return self.reference.action(base[1], remaining, abort)


def eligible_states(sequences, commands, idle):
    effects = defaultdict(lambda: defaultdict(list))
    for words, actions, _ in sequences:
        for before, action, after in zip(words[:-1], actions, words[1:], strict=True):
            effects[before][action].append(int(before != after))
    return {word for word, choices in effects.items() if len(choices[idle]) >= MIN_SUPPORT
            and any(len(choices[action]) >= MIN_SUPPORT and mean(choices[action]) - mean(choices[idle]) >= EFFECT_GAP
                    for action in commands if action != idle)}


def feedback(samples, trigger, commands, idle, floor):
    sequences = []
    for trial, raw in samples:
        words, actions = trajectory.path(trial)
        start = replay.first(trigger, words)
        if start is not None and start < len(actions):
            sequences.append((words[start:], actions[start:], raw - floor))
    possible = eligible_states(sequences, commands, idle)
    learned = rules.contrast_tables(sequences, commands, idle, (), ())['observation']
    return tuple((token, action) for (token,), action in learned if token in possible), len(possible)


def restore(reference, horizon, plan, *, evidence=False):
    (tag, _, details), _ = plan[0]
    if tag == TAG:
        trigger, model = details
        return trajectory.DeadlineController(Feedback(reference, trigger, dict(model), evidence=evidence))
    return replay.restore(reference, horizon, plan, evidence=evidence)


def compare(identity):
    family, law, draw = identity
    panel = external if family == ALLOCATION else event.panel(True)
    seed = f'disclosed-event-composition:{family}:{draw}'
    world = panel.Episodes(family, law, 0, f'{seed}:train')
    try:
        cap, reference = world.pressure_capability(), panel.reference(world)
        commands = tuple(action for action in cap.allowed_commands if action != reference.fallback)
        trials = trajectory.evidence.Trials(world, cap, protected.FIT_BUDGET, world.baseline, lambda _: world.raw)
        baseline, scouts, gather = [], [], trials.gather

        def capture(actor, count, stage):
            samples = gather(actor, count, stage)
            if stage == 'preview_reference':
                baseline.extend(trajectory.path(trial) for trial, _ in samples)
            elif stage == 'preview_unstructured':
                scouts.extend(samples)
            return samples

        plans, eligible, samples = {}, 0, []
        with patch.object(world, 'discovery_scope', True), patch.object(trials, 'gather', capture):
            trigger, _ = acquisition.search(trials, reference, cap, seed, ranked=True, reference_context=True)
            if trigger and trials.clean:
                waiting, idle = Counter(), baseline[0][1][0]
                for readings, _ in baseline:
                    start = replay.first(trigger, readings)
                    if start is not None:
                        waiting.update(readings[1:start])
                omit = waiting.most_common(1)[0][0] if waiting else None
                explorer = replay.EventPreview(reference, trigger, omit, commands=commands, seed=f'{seed}:composition')
                samples = scouts + gather(trajectory.DeadlineController(explorer), trials.available(), 'event_feedback_fit')
                bank = replay.fit_bank(samples, trigger, omit, trials.floor)
                table, eligible = feedback(samples, trigger, commands, idle, trials.floor)
                if trials.clean:
                    if bank:
                        plans['literal_continuation'] = (((replay.TAG, True, (trigger, omit, bank)), ()),)
                    if table:
                        plans['public_state_feedback'] = (((TAG, 'observation', (trigger, table)), ()),)
        charge = world.spent
        if charge != sum(item[2] for item in trials.receipts):
            raise ValueError('all protected action evidence must be charged')
    finally:
        world.close()

    pressure, pressure_charge = None, 0
    if plans:
        with patch.object(protected, 'design', panel):
            pressure, pressure_charge, _ = protected.sentinel(family, law, seed, charge)
    rows = []
    for arm in ('literal_continuation', 'public_state_feedback'):
        with patch.object(protected.audit, 'restore', restore):
            candidate = plans.get(arm, ()) if pressure is None else ()
            outcome = protected.audit.admit_and_assess(panel, family, law, seed, candidate, charge + pressure_charge)
        audit = outcome.pop('audit')
        outcome.pop('mode')
        rows.append(dict(family=family, law=law, draw=draw, arm=arm, samples=len(samples), found=trigger is not None,
                         eligible=eligible, proposed=arm in plans, pressure=pressure, admission=audit['status'], **outcome))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--first-draw', type=int, required=True)
    parser.add_argument('--draws', type=int, default=8)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    cases = product((ALLOCATION, INVESTMENT), ('stationary', 'objective', 'observation', 'actions'),
                    range(args.first_draw, args.first_draw + args.draws))
    with ProcessPoolExecutor(max_workers=4) as pool:
        write_csv(args.output, [row for group in pool.map(compare, cases) for row in group])
