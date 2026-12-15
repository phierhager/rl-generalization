"""Measure whether a competent continuation reveals an individual action effect."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from random import Random
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import evidence_selected_control as protected
from wide_transfer import return_map_transfer_external as design
from wide_transfer.envelope_learner import DeadlineController


FAMILIES = tuple(design.NOMINATIONS)
LAWS = 'stationary', 'dynamics', 'objective', 'observation', 'actions'
COMMANDS = design.tasks.COMMANDS


def eligible(family, law, reading, command):
    if command not in COMMANDS:
        return False
    if family != design.tasks.GROUP:
        return True
    if law == 'observation':
        task = design.TASKS[family]
        reading = (reading-task.offset)*pow(task.scale, -1, task.modulus) % task.modulus
    return reading == 20


class Completion:
    guards, table = {}, {}

    def __init__(self, family, law, witness, horizon, seed, *, randomized, substitute):
        self.family, self.law, self.witness = family, law, witness
        self.substitute, self.randomized = substitute, randomized
        self.fallback = witness.fallback
        self.representation = self
        generator = Random(f'{seed}:other-decisions')
        self.alternatives = tuple(generator.choice(COMMANDS) for _ in range(horizon))
        self.intervention = None

    @staticmethod
    def token(observation):
        return observation[0] if isinstance(observation, tuple) else observation

    def start(self, observation):
        return 0, self.token(observation), self.witness.representation.start(observation)

    def advance(self, state, action, observation):
        age, _, reference = state
        return age+1, self.token(observation), self.witness.representation.advance(reference, action, observation)

    def action(self, state, remaining, abort=False):
        age, reading, reference = state
        command = self.witness.action(reference, remaining, abort)
        if abort:
            return command
        if self.intervention is None and eligible(self.family, self.law, reading, command):
            self.intervention = age
        if age == self.intervention and self.substitute:
            return COMMANDS[(COMMANDS.index(command)+1) % len(COMMANDS)]
        if self.intervention is not None and age > self.intervention and self.randomized and command in COMMANDS:
            return self.alternatives[age]
        return command

    def contradiction(self, _state, _action, _result):
        return False


def rollout(family, law, seed, *, randomized, substitute):
    world = design.Episodes(family, law, 0, seed)
    try:
        actor = Completion(family, law, design.witness(world, law), world.interface.horizon, seed,
                           randomized=randomized, substitute=substitute)
        deadline = world.interface.horizon + 1
        trials = protected.Trials(world, world.pressure_capability(), deadline, world.baseline, lambda _: world.raw)
        with patch.object(world, 'discovery_scope', True):
            completed = trials.sample(DeadlineController(actor), 'matched_terminal_contrast')
        if completed is None or not trials.clean:
            raise ValueError('every contrast requires a full authenticated protected rollout')
        trial, raw = completed
        evidence = protected.words_and_commands(trial, include_terminal=True)
        gain = (raw-world.baseline)/(design.ceiling(family, law)-world.baseline)
        return actor.intervention, evidence, gain, world.spent
    finally:
        world.close()


def compare(identity):
    family, law, draw = identity
    seed = f'disclosed-terminal-decision-contrast:{family}:{draw}'
    outcomes = {}
    for randomized, substitute in product((False, True), repeat=2):
        outcomes[randomized, substitute] = rollout(family, law, seed, randomized=randomized, substitute=substitute)
    age = outcomes[False, False][0]
    if age is not None:
        initial = outcomes[False, False][1]
        for moment, evidence, _, _ in outcomes.values():
            if moment != age or initial[0][:age+1] != evidence[0][:age+1] or initial[1][:age] != evidence[1][:age]:
                raise ValueError('the paired treatment must share all evidence up to the first changed action')
    rows = []
    for randomized, mode in ((False, 'witness_completion'), (True, 'random_completion')):
        _, _, anchored, typical = outcomes[randomized, False]
        _, _, changed, changed_charge = outcomes[randomized, True]
        rows.append(dict(family=family, law=law, draw=draw, completion=mode, intervention=age,
                         witness_action_gain=anchored, changed_action_gain=changed, local_contrast=anchored-changed,
                         charged=typical+changed_charge))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--first-draw', type=int, required=True)
    parser.add_argument('--draws', type=int, default=64)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    cases = product(FAMILIES, LAWS, range(args.first_draw, args.first_draw+args.draws))
    with ProcessPoolExecutor(max_workers=4) as pool:
        write_csv(args.output, [row for group in pool.map(compare, cases) for row in group])
