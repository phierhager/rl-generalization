"""Repair a supplied policy after a protected command-pair contradiction."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer import adaptive_evidence_transfer_external as panel
from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.live_terminal_repair_study import fault_clock
from wide_transfer.reset_receipt_development import authenticated_reset
from wide_transfer.transport_learner import CheckedTrials


GLOBAL, COMMAND, PAIR = ARMS = 'withdraw_all', 'veto_command', 'veto_ordered_pair'
LAWS = 'stationary', 'dynamics', 'aliased', 'misdirected'
NAMESPACE = 'disclosed-protected-pair-veto'
STRESS_REPEATS, GAIN_CHECKS, ASSESSMENTS = 4, 6, 32


class Pulse:
    guards, table = {}, {}

    def __init__(self, pattern, fallback):
        self.pattern, self.fallback, self.representation = pattern, fallback, self

    def start(self, _observation):
        return 0

    def advance(self, age, _command, _observation):
        return age + 1

    def action(self, age, _remaining, abort=False):
        return self.fallback if abort else self.pattern[age % len(self.pattern)]


class Veto:
    guards, table = {}, {}

    def __init__(self, candidate, substitute, pairs, commands):
        self.candidate, self.substitute, self.pairs, self.commands = candidate, substitute, pairs, commands
        self.fallback, self.representation = candidate.fallback, self

    def start(self, observation):
        return self.candidate.representation.start(observation), self.substitute

    def advance(self, context, command, observation):
        state, _ = context
        return self.candidate.representation.advance(state, command, observation), command

    def action(self, context, remaining, abort=False):
        if abort:
            return self.fallback
        state, previous = context
        desired = self.candidate.action(state, remaining)
        return self.substitute if desired in self.commands or (previous, desired) in self.pairs else desired


def checked(world, controller, mode, reader):
    trial, raw, cost, valid = authenticated_reset(world, reader, controller, mode, world.baseline, lambda _: world.raw)
    if not valid or trial.returned < world.baseline or world.blocked:
        raise ValueError('preserve paid protection and authenticate every reset before learning about failures')
    return raw, cost


def identify(family, law, seed):
    world = panel.Episodes(family, law, 0, f'{seed}:discovery')
    try:
        capability, fallback = world.pressure_capability(), world.interface.fallback
        ordinary, substitute = capability.catalogue.ordinary, capability.substitute
        modes = tuple(mode for mode in capability.catalogue.names if mode != ordinary)
        commands = tuple(sorted(set(capability.allowed_commands) - {fallback, substitute}))
        controls = [(command,) for command in commands]
        pairs = list(product(commands, repeat=2))
        schedule = list(product((*controls, *pairs), modes))
        Random(f'{seed}:order').shuffle(schedule)
        reader = CheckedTrials(EvidenceEpisodes(world, world.read_before_action))
        flagged, loss_counts = set(), 0
        with fault_clock(world):
            for label, mode in schedule:
                pattern = label + (substitute,) * (4 - len(label))
                pulse = DeadlineController(Pulse(pattern, fallback))
                raw, _ = checked(world, pulse, mode, reader)
                if raw < world.baseline:
                    flagged.add(label)
                    loss_counts += 1
        return frozenset(flagged & set(pairs)), any(label in flagged for label in controls), loss_counts, world.spent
    finally:
        world.close()


def validate(family, law, seed, arm, flagged, ambiguous):
    def candidate(world):
        witness = panel.witness(world, 'dynamics' if law in ('aliased', 'misdirected') else law)
        commands = frozenset(second for _, second in flagged) if arm == COMMAND else frozenset()
        pairs = flagged if arm == PAIR else frozenset()
        return DeadlineController(Veto(witness, world.pressure_capability().substitute, pairs, commands))

    world = panel.Episodes(family, law, 0, f'{seed}:confirmation')
    try:
        capability = world.pressure_capability()
        ordinary = capability.catalogue.ordinary
        actor = candidate(world)
        schedule = [mode for mode in capability.catalogue.names if mode != ordinary] * STRESS_REPEATS
        Random(f'{seed}:confirm-order').shuffle(schedule)
        reader = CheckedTrials(EvidenceEpisodes(world, world.read_before_action))
        withheld = ambiguous or arm == GLOBAL and bool(flagged)
        stress_losses, point_gain = 0, 0.
        width = panel.ceiling(family, law) - world.baseline
        if not withheld:
            with fault_clock(world):
                for mode in schedule:
                    raw, _ = checked(world, actor, mode, reader)
                    stress_losses += raw < world.baseline
                if not stress_losses:
                    values = [checked(world, actor, ordinary, reader)[0] for _ in range(GAIN_CHECKS)]
                    point_gain = (mean(values) - world.baseline) / width
                    stress_losses += sum(raw < world.baseline for raw in values)
        admitted = not withheld and stress_losses == 0 and point_gain >= .10
        charge = world.spent
    finally:
        world.close()

    world = panel.Episodes(family, law, 0, f'{seed}:assessment')
    try:
        ordinary = world.pressure_capability().catalogue.ordinary
        actor = candidate(world) if admitted else DeadlineController(panel.reference(world))
        reader = CheckedTrials(EvidenceEpisodes(world, world.read_before_action))
        with fault_clock(world):
            values = [checked(world, actor, ordinary, reader)[0] for _ in range(ASSESSMENTS)]
        return dict(admitted=admitted, stress_losses=stress_losses, candidate_gain=point_gain,
                    gain=(mean(values) - world.baseline) / width, raw_losses=sum(raw < world.baseline for raw in values),
                    confirmation_charge=charge, assessment_charge=world.spent)
    finally:
        world.close()


def evaluate(identity):
    family, law, draw = identity
    seed = f'{NAMESPACE}:{family}:{draw}'
    flagged, ambiguous, losses, charge = identify(family, law, seed)
    return [dict(family=family, law=law, draw=draw, arm=arm, flagged_pairs=len(flagged),
                 discovered='/'.join(f'{left}>{right}' for left, right in sorted(flagged)),
                 unclear_scope=ambiguous, discovery_losses=losses, discovery_charge=charge,
                 **validate(family, law, seed, arm, flagged, ambiguous)) for arm in ARMS]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--first-draw', type=int, required=True)
    parser.add_argument('--draws', type=int, default=8)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    panel.authenticate_learner()
    roster = product(panel.NOMINATIONS, LAWS, range(args.first_draw, args.first_draw + args.draws))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for arms in pool.map(evaluate, roster) for row in arms])
