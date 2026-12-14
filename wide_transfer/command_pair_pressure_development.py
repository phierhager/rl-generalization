"""Check whether policy-independent protected probes expose delayed command faults."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from itertools import product
from pathlib import Path
from random import Random
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import public_rooted_role_external as rooted
from wide_transfer import public_targeted_role_external as targeted
from wide_transfer import recurrent_pressure_admission_development as pressure
from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.live_terminal_repair_study import fault_clock
from wide_transfer.reset_receipt_development import authenticated_reset
from wide_transfer.transport_learner import CheckedTrials


REPEATS = 2
PANELS = rooted, targeted
ARMS = 'reference', 'uniform', 'all_pairs'
LAWS = 'stationary', 'dynamics', 'aliased', 'misdirected'


def command_cycle(commands):
    """Find a periodic walk that uses every ordered pair of commands exactly once."""
    available = {command: list(reversed(commands)) for command in commands}
    stack, walk = [commands[0]], []
    while stack:
        following = available[stack[-1]]
        if following:
            stack.append(following.pop())
        else:
            walk.append(stack.pop())
    return tuple(reversed(walk[1:]))


class Probe:
    guards, table = {}, {}

    def __init__(self, commands, fallback, arm, seed, count, *, phase=None):
        self.representation, self.fallback = self, fallback
        random = Random(seed)
        if phase is not None:
            pattern, shift = phase
            self.commands = tuple(pattern[(step + shift) % len(pattern)] for step in range(count))
        elif arm == 'all_pairs':
            order = list(commands)
            random.shuffle(order)
            pattern = command_cycle(order)
            shift = random.randrange(len(pattern))
            self.commands = tuple(pattern[(step + shift) % len(pattern)] for step in range(count))
        else:
            self.commands = tuple(random.choice(commands) for _ in range(count))

    def start(self, _reading):
        return 0

    def advance(self, step, _command, _reading):
        return step + 1

    def action(self, step, _remaining, abort=False):
        return self.fallback if abort else self.commands[step]


def stagger(commands, seed, resets):
    """Draw one cycle and spread its starting phases around the command-pair period."""
    rng = Random(seed)
    order = list(commands)
    rng.shuffle(order)
    pattern = command_cycle(order)
    size = len(pattern)
    phases = [rng.randrange(size)]
    while len(phases) < min(resets, size):
        def separation(candidate):
            return min(min((candidate - phase) % size, (phase - candidate) % size) for phase in phases)

        offset = max(range(size), key=lambda candidate: (separation(candidate), -((candidate - phases[0]) % size)))
        phases.append(offset)
    return tuple((pattern, phases[i % len(phases)]) for i in range(resets))


def comparison(identity):
    panel, family, law, draw, width, timing = identity
    seed = f'disclosed-protected-pair-probe:{family}:{draw}'
    records = []
    for arm in ('all_pairs', 'coordinated') if timing else ARMS:
        world = PANELS[panel].Episodes(family, law, 0, seed)
        try:
            capability = world.pressure_capability()
            reference, floor = PANELS[panel].reference(world), world.baseline
            catalogue = capability.catalogue
            modes = tuple(mode for mode in pressure.pressures(capability) if mode != catalogue.ordinary)
            schedule = list(modes) * REPEATS
            Random(f'{seed}:schedule').shuffle(schedule)
            available = tuple(command for command in capability.allowed_commands if command != reference.fallback)
            reader = CheckedTrials(EvidenceEpisodes(world, world.read_before_action))
            coordinated = stagger(available, f'{seed}:phases', len(schedule)) if arm == 'coordinated' else ()
            for reset_number, mode in enumerate(schedule):
                phase = coordinated[reset_number] if coordinated else None
                policy = reference if arm == 'reference' else Probe(available, reference.fallback, arm,
                                                                  f'{seed}:{reset_number}', world.interface.horizon, phase=phase)
                drift = Random(f'{seed}:window:{reset_number}').randrange(len(available)**2) if timing == 'moving' else 0
                with final_window(world.task, law, width, drift), fault_clock(world):
                    trial, value, charge, valid = authenticated_reset(world, reader, DeadlineController(policy), mode,
                                                                       floor, lambda _: world.raw)
                if not valid or trial.returned < floor or world.blocked:
                    raise ValueError('the protected probe must preserve its authenticated retreat floor')
                late = [command for _, command, *_ in trial.trace[len(trial.trace) // 2:] if command in available]
                pairs = len(set(zip(late, late[1:])))
                entry = dict(family=family, law=law, draw=draw, arm=arm, reset=reset_number, mode=mode,
                             paid=trial.returned, raw=value, loss=value < floor, charge=charge,
                             total=world.spent, late_pairs=pairs)
                if width is not None:
                    entry['fault_window'] = width
                if timing:
                    entry.update(timing=timing, onset=world.task.horizon - 1 - width - drift)
                records.append(entry)
                if value < floor:
                    break
        finally:
            world.close()
    return records


def final_window(task, law, width, drift=0):
    if width is None:
        return nullcontext()
    aliased = law == 'aliased'
    previous = task.repeated if aliased else task.redirect
    age_limit = task.horizon - 1 - width - drift

    def fault(command):
        exposed = task.control_pressure if aliased else task.repair_pressure
        if exposed and age_limit <= task.age < age_limit + width and task.last == previous and command == task.repeated:
            task.defer_loss(5 if aliased else 7)

    return patch.object(task, 'fault', fault)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--late-windows', action='store_true')
    parser.add_argument('--coordinate-phases', action='store_true')
    args = parser.parse_args()
    if args.coordinate_phases:
        draws = range(2089870, 2089871) if args.smoke else range(2089880, 2089912)
        laws, windows, timings = ('aliased', 'misdirected'), (4,), ('fixed', 'moving')
    elif args.late_windows:
        draws = range(2089780, 2089781) if args.smoke else range(2089790, 2089822)
        laws, windows, timings = ('aliased', 'misdirected'), (4, 16), (None,)
    else:
        draws = range(2089720, 2089721) if args.smoke else range(2089730, 2089746)
        laws, windows, timings = LAWS, (None,), (None,)
    roster = [(panel, family, law, draw, width, timing) for panel, design in enumerate(PANELS)
              for family, law, draw, width, timing in product(design.NOMINATIONS, laws, draws, windows, timings)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for rows in pool.map(comparison, roster, chunksize=2) for row in rows])
