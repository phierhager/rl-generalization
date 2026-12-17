"""Measure rare payoff access in disclosed native retrieval under fixed protected probes."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from random import Random

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import live_report_group_external as panel
from wide_transfer.live_report_group_external_tasks import ABSENT, RETRIEVAL, WIDTH, NativeUnlockPickup, retrieval_plan
from wide_transfer.scope_monitor_tasks import KEEP


DRAWS = range(2310700, 2310764)
LAWS = 'stationary', 'objective'
STAGES = 'unprepared', 'picked_key', 'opened_door', 'dropped_key', 'paid'
REPEATED_RESETS = 128
LOSS, SUCCESS = 'unpaid_box', 'paid_box'


def commands():
    world = panel.Episodes(RETRIEVAL, 'stationary', 0, 'disclosed-retrieval-command-scope')
    try:
        allowed = world.pressure_capability().allowed_commands
        if KEEP not in allowed:
            raise ValueError('neutral retrieval must admit the protected hold command')
        return tuple(sorted(set(allowed) - {world.interface.fallback}))
    finally:
        world.close()


def normal_state(task):
    native = task.native
    return (task.cell(native.agent_pos), native.agent_dir, bool(native.grid.grid[task.door_cell].is_open),
            task.key_cell, native.carrying is not None, task.marked)


class Course:
    """Enumerate transitions using the native simulator at restored public states."""

    def __init__(self, task, law, choices):
        self.task, self.native, self.law, self.choices = task, task.native, law, choices
        self.initial = normal_state(task)
        self.fixed_cells = list(self.native.grid.grid)
        self.key = self.fixed_cells[self.initial[3]]
        self.fixed_cells[self.initial[3]] = None

    def successor(self, state, command):
        if state in (LOSS, SUCCESS) or command == KEEP:
            return state
        square, heading, opened, key, carries, marked = state
        task, native = self.task, self.native
        native.grid.grid[:] = self.fixed_cells
        native.agent_pos, native.agent_dir = (square % WIDTH, square // WIDTH), heading
        door = native.grid.grid[task.door_cell]
        door.is_open, door.is_locked = opened, not opened
        native.carrying = self.key if carries else None
        if key != ABSENT:
            native.grid.grid[key] = self.key
        task.key_cell, task.marked = key, marked
        native.step_count = 0
        task.age, task.done, task.value = 0, False, 0.
        task.update(command, self.law, True)
        if task.done:
            return SUCCESS if task.value > 0. else LOSS
        return normal_state(task)

    def graph(self):
        states, index, edges = [self.initial, LOSS, SUCCESS], {self.initial: 0, LOSS: 1, SUCCESS: 2}, []
        for state in states:
            row = []
            for command in self.choices:
                outgoing = self.successor(state, command)
                if outgoing not in index:
                    index[outgoing] = len(states)
                    states.append(outgoing)
                row.append(index[outgoing])
            edges.append(row)
        return states, np.asarray(edges), index


def stage(state):
    if state in (LOSS, SUCCESS):
        return 4 if state == SUCCESS else 3
    _, _, opened, _, carries, _ = state
    return 3 if opened and not carries else 2 if opened else int(carries)


def probabilities(edges, stages, horizon):
    scores = np.zeros((horizon+1, len(stages), len(STAGES)-1))
    scores[0] = stages[:, None] >= np.arange(1, len(STAGES))
    for clock in range(1, horizon+1):
        scores[clock] = scores[clock-1, edges].mean(axis=1)
    return scores


def repeated(edges, horizon, seed):
    rng = Random(seed)
    successes = 0
    for _ in range(REPEATED_RESETS):
        current, previous = 0, -1
        seen = set()
        for _ in range(horizon):
            pair = current, previous
            if pair in seen:
                break
            seen.add(pair)
            current, previous = edges[current, rng.randrange(edges.shape[1])], current
            if current in (1, 2):
                break
        successes += current == 2
    return int(successes)


def replay_course(seed, law, states, edges, index, choices, *, random_after=None):
    """Check a witness or random continuation in the unmodified native course."""
    task = NativeUnlockPickup(seed, law)
    try:
        task.reset(law, True, (0., 0.), (False, False))
        locations = {0: (0, 0)}
        state = index[normal_state(task)]
        rng = Random(f'{seed}:native-check:{random_after}')
        for clock in range(1, task.span+1):
            square, heading, opened, key, carries, marked = states[state]
            if random_after is None or clock <= random_after:
                command = retrieval_plan(square, heading, task.door_cell, opened, key, task.box_cell, carries, marked,
                                         law == 'objective')
            else:
                command = rng.choice(choices)
            state = edges[state, choices.index(command)]
            before = task.value
            task.age = clock-1
            if clock == task.span:
                # The native task opens its next course at the boundary. Only the payout can be retained here.
                task.update(command, law, True)
                if (task.value > before) != (state == 2):
                    raise ValueError('the terminal payout differs from the enumerated native path')
            else:
                task.update(command, law, True)
                actual = SUCCESS if task.value > before else LOSS if task.done else normal_state(task)
                if states[state] != actual:
                    raise ValueError('an enumerated public transition differs from native replay')
            locations.setdefault(stage(states[state]), (state, clock))
            if state in (1, 2):
                break
        return locations
    finally:
        task.close()


def compare(case):
    law, draw, choices = case
    seed = f'disclosed-native-retrieval-reachability:{draw}'
    task = NativeUnlockPickup(seed, law)
    try:
        task.reset(law, True, (0., 0.), (False, False))
        states, edges, index = Course(task, law, choices).graph()
        score = probabilities(edges, np.array(list(map(stage, states))), task.span)
        first_success = np.flatnonzero(score[:, 0, -1] > 0.)
        scout = repeated(edges, task.span, f'{seed}:repeated')
        prefixes = replay_course(seed, law, states, edges, index, choices)
        for charge in (0, prefixes.get(2, (None, 0))[1]):
            replay_course(seed, law, states, edges, index, choices, random_after=charge)
        for milestone, label in enumerate(STAGES):
            known = prefixes.get(milestone)
            yields = score[task.span-known[1], known[0]] if known else (None,) * (len(STAGES)-1)
            row = dict(law=law, draw=draw, preparation=label, reachable=known is not None,
                       preparation_charge=known[1] if known else None, states=len(states),
                       shortest_payoff=int(first_success[0]) if len(first_success) else None,
                       repeated_trials=REPEATED_RESETS, repeated_positive=scout)
            yield dict(row, **dict(zip(STAGES[1:], yields, strict=True)))
    finally:
        task.close()


def evaluate(case):
    return list(compare(case))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    cases = product(LAWS, DRAWS[:1] if args.smoke else DRAWS, (commands(),))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for group in pool.map(evaluate, cases) for row in group])
