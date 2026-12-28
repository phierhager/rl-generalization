"""Compose checked one-command effects over observable sets of available options."""

from collections import defaultdict
from dataclasses import dataclass
from random import Random
from unittest.mock import patch

from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.recurrent_interface_invariance import Reference
from wide_transfer.reset_receipt_development import authenticated_reset
from wide_transfer.transport_learner import CheckedTrials


SCOUTS, PROBES, FOLLOW = 18, 72, 4
MIN_REPEATS = 3
LITERAL, COMPOSE = 'observed_reading', 'compose_active_flags'


def raw_reading(observation):
    return observation[0] if isinstance(observation, tuple) else observation


def public_trace(trial):
    return (raw_reading(trial.observation),
            *(raw_reading(outcome.observation) for _, _, outcome in trial.trace if not outcome.done))


@dataclass(frozen=True)
class Rule:
    width: int
    commands: tuple


class FirstCommand:
    """Randomize the first command within each public start reading."""

    def __init__(self, reference, commands, seed):
        self.reference, self.representation = reference, self
        self.fallback, self.guards, self.table = reference.fallback, {}, {}
        self.commands, self.random = commands, Random(f'{seed}:command-effects')
        self.assignments = defaultdict(list)

    def start(self, observation):
        reading = raw_reading(observation)
        order = self.assignments[reading]
        if not order:
            order.extend(self.commands)
            self.random.shuffle(order)
        self.assigned = order.pop()
        return 0, self.reference.representation.start(reading)

    def advance(self, state, action, observation):
        age, reference = state
        return age + 1, self.reference.representation.advance(reference, action, raw_reading(observation))

    def action(self, state, remaining, abort=False):
        age, reference = state
        if abort or age >= FOLLOW:
            return self.fallback
        if age == 0:
            return self.assigned
        return self.reference.action(reference, remaining)


def singleton_flags(histories, commands):
    if len(histories) != SCOUTS or len(commands) < 2 or any(len(set(history)) != 1 for history in histories):
        return ()
    starts = tuple(sorted({history[0] for history in histories}))
    if len(starts) != len(commands) or any(reading <= 0 or reading & (reading - 1) for reading in starts):
        return ()
    return starts


def checked_effects(probes, starts, commands):
    width = max(starts) * 2
    outcomes = defaultdict(list)
    if any(reading not in starts for reading, *_ in probes):
        return None
    for reading, action, history, *_ in probes:
        outcomes[reading, action].append(any(next_reading // width > 0 for next_reading in history[1:]))
    assignments = []
    for reading in starts:
        rows = {command: outcomes[reading, command] for command in commands}
        if any(len(row) < MIN_REPEATS for row in rows.values()):
            return None
        advances = [command for command, outcomes in rows.items() if all(outcomes)]
        if len(advances) != 1 or any(any(outcomes) for command, outcomes in rows.items() if command != advances[0]):
            return None
        assignments.append((reading, advances[0]))
    if len({command for _, command in assignments}) != len(starts):
        return None
    return Rule(width, tuple(assignments))


def acquire(world, reference, capability, floor, seed):
    commands = tuple(sorted(set(capability.allowed_commands) - {reference.fallback, capability.substitute}))
    reader = CheckedTrials(EvidenceEpisodes(world, world.read_before_action))
    ordinary = capability.catalogue.ordinary
    histories, scouting, probes = [], [], []
    valid, program = True, None
    start = world.spent

    def test(controller):
        return authenticated_reset(world, reader, controller, ordinary, floor, lambda _: world.raw)

    with patch.object(world, 'discovery_scope', True):
        reference_actor = DeadlineController(Reference(reference, raw_reading))
        for _ in range(SCOUTS):
            trial, value, charge, checked = test(reference_actor)
            scouting.append((value, charge, checked))
            valid = checked and value >= floor
            if not valid:
                break
            histories.append(public_trace(trial))
        starts = singleton_flags(histories, commands)
        if starts:
            experiment = FirstCommand(reference, commands, seed)
            actor = DeadlineController(experiment)
            for _ in range(PROBES):
                trial, value, charge, checked = test(actor)
                history = public_trace(trial)
                probes.append((history[0], experiment.assigned, history, value, charge, checked))
                valid = checked and value >= floor
                if not valid:
                    break
            if valid:
                program = checked_effects(probes, starts, commands)

    charge = world.spent - start
    if (world.discovery_scope or any(stratum != 0 for stratum in world.discovery_strata)
            or charge != sum(item[-2] for item in (*scouting, *probes))):
        raise ValueError('every command effect needs the authenticated local reset and exact charge')
    return program, charge, bool(valid), scouting, probes


class Policy:
    guards, table = {}, {}

    def __init__(self, reference, rule, mode, evidence):
        self.reference, self.representation, self.fallback = reference, self, reference.fallback
        self.rule, self.mode = rule, mode
        self.public = raw_reading if evidence else lambda reading: reading
        self.known = sum(flag for flag, _ in rule.commands)

    def start(self, observation):
        reading = self.public(observation)
        return reading, self.reference.representation.start(reading)

    def advance(self, state, action, observation):
        reading = self.public(observation)
        return reading, self.reference.representation.advance(state[1], action, reading)

    def action(self, state, remaining, abort=False):
        if abort:
            return self.fallback
        reading, reference = state
        if self.mode == LITERAL:
            for flag, command in self.rule.commands:
                if reading == flag:
                    return command
        else:
            active = reading % self.rule.width
            if reading >= 0 and not active & ~self.known:
                for flag, command in self.rule.commands:
                    if active & flag:
                        return command
        return self.reference.action(reference, remaining)
