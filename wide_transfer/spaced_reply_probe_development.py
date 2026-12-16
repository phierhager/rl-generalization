"""Test whether isolated protected pulses resolve delayed reply windows."""

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from itertools import batched, product
from pathlib import Path
from random import Random
from unittest.mock import patch

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import complete_cycle_reply as clock
from wide_transfer import complete_cycle_reply_study as disclosed
from wide_transfer import delayed_joint_reply_external as external
from wide_transfer import public_joint_reply_development as replies


LATENT = 'delayed_latent_transfer_assays'
REPETITIONS, CHECK_RESETS, BUDGET = 4, 12, 18_000


@dataclass(frozen=True)
class ReplyPair:
    period: int
    observed: tuple
    cue: int
    pulses: tuple
    windows: tuple
    alphabets: tuple
    commands: tuple


class AssignedProbe(replies.TimedProbe):
    def __init__(self, reference, period):
        super().__init__(reference, (), None)
        self.period, self.schedule = period, ()

    def action(self, state, remaining, abort=False):
        if abort:
            return self.fallback
        cycle, phase = divmod(state[0], self.period)
        if cycle < len(self.schedule):
            assigned = self.schedule[cycle].get(phase)
            if assigned is not None:
                return assigned
        return self.reference.action(state[1], remaining)


def passive_roles(waves):
    period = clock.complete_cycle_period(waves[::2])
    if period is None or clock.complete_cycle_period(waves[1::2]) != period:
        return None
    blocked = replies.blocks(waves, period)
    observed = tuple(tuple(map(int, np.unique(blocked[::2, ..., phase]))) for phase in range(period))
    if replies.novel(blocked[1::2], observed).any():
        return None
    cues = [phase for phase, values in enumerate(observed) if len(values) > 1]
    return (period, observed, cues[0]) if len(cues) == 1 else None


def collect(trials, actor, schedules, observed, stage):
    result = []
    for schedule in schedules:
        actor.schedule = tuple(dict(pulses) for pulses in schedule)
        batch = replies.gather(trials, actor, 1, stage)
        if batch is None:
            return None
        words, actions = batch
        if clock.complete_cycle_period(words) != actor.period:
            return None
        waves = replies.blocks(words, actor.period)[0]
        if len(waves) != len(schedule):
            return None
        for cycle, pulses in enumerate(schedule):
            if any(actions[0, cycle * actor.period + phase] != command for phase, command in pulses):
                return None
        marks = replies.novel(waves, observed)
        result.append(tuple(tuple((int(phase), int(row[phase])) for phase in np.flatnonzero(mask))
                            for row, mask in zip(waves, marks, strict=True)))
    return result


def isolated_schedules(commands, cue, cycles, seed):
    rng = Random(seed)
    alternatives = [(pulse,) for pulse in product(range(cue - 1), commands)] + [()]
    sequence = []
    for _ in range(REPETITIONS):
        rng.shuffle(alternatives)
        sequence.extend(alternatives)
    sequence.extend([()] * (-len(sequence) % cycles))
    return tuple(batched(sequence, cycles))


def isolated_windows(schedules, observations, cue):
    measured = defaultdict(list)
    controls = []
    for index, (schedule, episode) in enumerate(zip(schedules, observations, strict=True)):
        for pulses, events in zip(schedule, episode, strict=True):
            if pulses:
                measured[pulses[0]].append((index, events))
            else:
                controls.append(events)
    if not controls or any(controls):
        return {}
    eligible, delays = set(), defaultdict(set)
    for (phase, command), seen in measured.items():
        if len({index for index, _ in seen}) < 3:
            continue
        if all(len(events) == 1 and phase < events[0][0] < cue for _, events in seen):
            eligible.add((phase, command))
            delays[command].update(events[0][0] - phase for _, events in seen)
    return {pulse: tuple(pulse[0] + lag for lag in sorted(delays[pulse[1]])) for pulse in sorted(eligible)
            if pulse[0] + max(delays[pulse[1]]) < cue}


def choose_pair(windows):
    eligible = [(left, right) for left, right in product(sorted(windows), repeat=2)
                if max(windows[left]) < min(windows[right])]
    if not eligible:
        return ()

    def order(pair):
        left, right = pair
        crossed = (left[0], right[1]) in windows and (right[0], left[1]) in windows
        return left[1] == right[1], not crossed, right[0], left[0], pair

    return min(eligible, key=order)


def verify_pair(windows, pair, observed):
    hits = 0
    values = Counter()
    for episodes in observed:
        for events in episodes:
            if len(events) != len(pair) or any(phase not in windows[pulse]
                                              for pulse, (phase, _) in zip(pair, events, strict=True)):
                continue
            hits += 1
            values[tuple(word for _, word in events)] += 1
    return hits, values


def investigate(trials, reference, capability, seed):
    passive = replies.gather(trials, reference, replies.REFERENCE_RESETS, 'spaced_passive')
    frame = passive_roles(passive[0]) if passive is not None else None
    if frame is None:
        return None, dict(status='unresolved_complete_cycles')
    period, observed, cue = frame
    choices = tuple(sorted(set(capability.allowed_commands) - set(passive[1].ravel()) - {reference.fallback}))
    cycles = passive[0].shape[1] // period
    actor = AssignedProbe(reference, period)
    schedules = isolated_schedules(choices, cue, cycles, seed)
    isolated = collect(trials, actor, schedules, observed, 'one_pulse_per_cycle')
    if isolated is None:
        return None, dict(status='unresolved_isolated_probes', period=period, cue=cue)
    windows = isolated_windows(schedules, isolated, cue)
    pair = choose_pair(windows)
    note = dict(period=period, cue=cue, independent_episodes=len(schedules), producers=len(windows),
                commands=len({command for _, command in windows}), eligible_pair=bool(pair))
    if not pair:
        return None, dict(note, status='no_separated_reply_windows')
    nominated = [pair]
    left, right = pair
    for alternate in ((left, (right[0], left[1])), ((left[0], right[1]), right)):
        if alternate not in nominated and all(pulse in windows for pulse in alternate):
            if max(windows[alternate[0]]) < min(windows[alternate[1]]):
                nominated.append(alternate)
    checks, alphabets = [], ()
    for schedule in nominated:
        held = collect(trials, actor, ((schedule,) * cycles,) * CHECK_RESETS, observed, 'fresh_paired_pulses')
        if held is None:
            return None, dict(note, status='unresolved_paired_probes')
        hits, values = verify_pair(windows, schedule, held)
        if not checks:
            alphabets = tuple(tuple(sorted(set(column))) for column in zip(*values, strict=True))
        checks.append(dict(pulses=schedule, windows=tuple(windows[pulse] for pulse in schedule),
                           expected=CHECK_RESETS * cycles, resolved=hits, pairs=len(values)))
    valid = all(check['expected'] == check['resolved'] for check in checks)
    layout = (ReplyPair(period, observed, cue, pair, tuple(windows[pulse] for pulse in pair), alphabets, choices)
              if valid else None)
    return layout, dict(note, status='validated_disjoint_readouts' if valid else 'falsified_paired_windows',
                        checks=json.dumps(checks))


def case(identity):
    family, law, draw = identity
    design = external if family == LATENT else disclosed.panel(disclosed.ALIGNED)
    world = design.Episodes(family, law, 0, f'disclosed-spaced-replies:{draw}:{law}')
    try:
        capability, reference = world.pressure_capability(), design.reference(world)
        trials = replies.evidence.Trials(world, capability, BUDGET, world.baseline, lambda _: world.raw)
        with patch.object(world, 'discovery_scope', True):
            _, details = investigate(trials, reference, capability, f'spaced-survey:{draw}')
        if sum(receipt[2] for receipt in trials.receipts) != world.spent or world.spent > BUDGET:
            raise ValueError('every discovery interaction must be metered')
        if not trials.clean:
            details['status'] = 'unverified_protected_evidence'
        return dict(family=family, law=law, draw=draw, **details, verified=trials.clean, charge=world.spent)
    finally:
        world.close()


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--first-draw', type=int, required=True)
    cli.add_argument('--draws', type=int, default=8)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    identities = product((LATENT, disclosed.FAMILY), ('stationary', 'observation', 'dynamics'),
                         range(args.first_draw, args.first_draw + args.draws))
    with ProcessPoolExecutor(max_workers=4) as pool:
        write_csv(args.output, list(pool.map(case, identities)))
