"""Test a compact affine observation repair on disclosed pressure traces."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import astuple, dataclass
from math import gcd
from pathlib import Path
from random import Random
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import checked_completion_external as disclosed
from wide_transfer import clock_context_motion as coded
from wide_transfer import evidence_selected_control as evidence
from wide_transfer import randomized_return_rules_study as qualification
from wide_transfer.envelope_learner import DeadlineController


FAMILY = disclosed.tasks.CHAMBER
ROSTER = range(256920, 256944)
PREFIX = 'disclosed-affine-clock-repair'
TOP_DIFFERENCES = 32
RECODED_BUDGET, FIT_BUDGET = 30000, 20000


@dataclass(frozen=True)
class Decoder:
    modulus: int
    inverse: int
    origin: int
    shift: int

    def decode(self, readings):
        return ((readings * self.inverse - self.origin) % self.modulus) + self.shift


def difference_candidates(words):
    counts = Counter(int(value) for value in np.diff(words, axis=1).ravel() if value)
    ranked = [value for value, _ in counts.most_common()]
    positive = [value for value in ranked if value > 0][:TOP_DIFFERENCES]
    negative = [value for value in ranked if value < 0][:TOP_DIFFERENCES]
    largest = int(words.max())
    moduli = {upper - lower for upper in positive for lower in negative if upper - lower > largest}
    return sorted(moduli), ranked[:TOP_DIFFERENCES]


def origin(wrapped, time, modulus, period):
    residual = (wrapped - time) % period
    labels = np.unique(residual)
    if len(labels) == 1:
        readings = np.unique(wrapped)
        gaps = np.diff(np.append(readings, readings[0] + modulus))
        gap = int(gaps.argmax())
        return int((readings[gap] + (gaps[gap] + 1) // 2) % modulus)
    if len(labels) == 2 and modulus % period:
        for first, second in (tuple(labels), tuple(reversed(labels))):
            upper = int(wrapped[residual == second].min())
            lower = int(wrapped[residual == first].max())
            if lower < upper and (second - first) % period == modulus % period:
                return (lower + upper + 1) // 2
    return None


def candidates(words, period):
    moduli, steps = difference_candidates(words[coded.TRAIN])
    time = np.arange(words.shape[1])
    preview = words[coded.TRAIN][:3]
    for modulus in moduli:
        if modulus <= words.max():
            continue
        for step in sorted({value % modulus for value in steps if gcd(value, modulus) == 1}):
            inverse = pow(step, -1, modulus)
            wrapped = (preview * inverse) % modulus
            if np.unique((wrapped - time) % period).size > 2:
                continue
            lower = origin((words[coded.TRAIN] * inverse) % modulus, time, modulus, period)
            if lower is None:
                continue
            shift = int(-((wrapped[0, 0] - lower) % modulus) % period)
            decoder = Decoder(modulus, inverse, lower, shift)
            decoded = decoder.decode(words)
            if np.all((decoded - time) % period == 0):
                role = coded.roles(decoded)
                if role and role.period == period:
                    yield decoder, decoded


def identify(words, period):
    supported = sorted(candidates(words, period), key=lambda option: np.ptp(option[1]))
    if not supported:
        return None, 0
    decoder, selected = supported[0]
    span = np.ptp(selected)
    ambiguous = any(np.ptp(values) == span and not np.array_equal(values, selected)
                    for _, values in supported[1:])
    return (None if ambiguous else decoder), len(supported)


def verified(decoder, words, role):
    return decoder is not None and np.all(words < decoder.modulus) and coded.roles(decoder.decode(words)) == role


class DecodedEpisodes:
    """Change public readings while leaving capability and outcome enforcement on the native interface."""

    def __init__(self, native, decoder):
        self.native, self.decoder = native, decoder

    def __getattr__(self, name):
        return getattr(self.native, name)

    def reset(self):
        return self.decoder.decode(self.native.reset())

    def read_before_action(self):
        return self.decoder.decode(self.native.read_before_action())

    def step(self, action):
        taken, outcome = self.native.step(action)
        return taken, outcome._replace(observation=self.decoder.decode(outcome.observation))


def collect(law, seed, idle_count, burst_count):
    world = disclosed.Episodes(FAMILY, law, 0, seed)
    try:
        capability, reference = world.pressure_capability(), disclosed.reference(world)
        commands = tuple(sorted(set(capability.allowed_commands) - {reference.fallback}))
        trial_size = world.interface.horizon + 1
        trials = evidence.Trials(world, capability, (idle_count + burst_count) * trial_size, world.baseline, lambda _: world.raw)
        bursts = DeadlineController(coded.motion.Burst(commands, f'{seed}:clock-recoding-bursts', reference.fallback))
        with patch.object(world, 'discovery_scope', True):
            first = trials.gather(DeadlineController(reference), idle_count, 'calm_clock_query')
            rest = trials.gather(bursts, burst_count, 'driven_clock_query')
        if not trials.clean or len(first) + len(rest) != idle_count + burst_count:
            raise ValueError('the disclosed repair assay needs authenticated neutral evidence')
        observations = [evidence.words_and_commands(trial, include_terminal=True)[0][:-1] for trial, _ in first + rest]
        return np.asarray(observations), world.spent
    finally:
        world.close()


def qualify(decoder, seed, upstream):
    def mapped(family, law, switch, key):
        return DecodedEpisodes(disclosed.Episodes(family, law, switch, key), decoder)

    panel = SimpleNamespace(Episodes=mapped, reference=disclosed.reference, ceiling=disclosed.ceiling)
    world = mapped(FAMILY, 'observation', 0, f'{seed}:nominate')
    try:
        with patch.object(world.native, 'discovery_scope', True):
            options, fitting = coded.nominate(world, panel.reference(world), world.pressure_capability(), FIT_BUDGET, seed)
    finally:
        world.close()
    rules = options[coded.CONDITIONED]
    charged = upstream + fitting['charge']
    with patch.object(qualification, 'RELEASE_BUDGET', RECODED_BUDGET):
        reason, pressure, _ = qualification.sentinel(FAMILY, 'observation', seed, charged) if rules else (None, 0, ())
    with patch.object(qualification.audit, 'restore', coded.restore):
        result = qualification.audit.admit_and_assess(panel, FAMILY, 'observation', seed,
                                                       rules if reason is None else (), charged + pressure)
    if result['charged'] > RECODED_BUDGET:
        raise ValueError('charge all decoder discovery and policy validation')
    return result['approved'], result['offered'], result['losses'], result['charged']


def case(draw):
    seed = f'{PREFIX}:{draw}'
    plain, nominal_charge = collect('stationary', f'{seed}:nominal', 0, 8)
    role = coded.roles(plain)
    if role is None:
        raise ValueError('the archived clock role must be supported before recoding')
    words, fit_charge = collect('observation', f'{seed}:discovery', 12, 12)
    check, check_charge = collect('observation', f'{seed}:verification', 0, 8)
    decoder, candidates_seen = identify(words, role.period)
    passed = verified(decoder, check, role)
    exposure = nominal_charge + fit_charge + check_charge
    approved, gain, losses, charged = qualify(decoder, seed, exposure) if passed else (False, 0., 0, exposure)
    plant = disclosed.TASKS[FAMILY]
    original = ((check - plant.offset) * pow(plant.scale, -1, plant.modulus)) % plant.modulus
    exact = passed and np.unique(decoder.decode(check) - original).size == 1
    permutation = list(range(plant.modulus))
    Random(f'{seed}:opaque-permutation').shuffle(permutation)
    opaque = np.asarray(permutation)[words]
    alternative, _ = identify(opaque, role.period)
    opaque_passed = verified(alternative, np.asarray(permutation)[check], role)
    mixed = words.copy()
    mixed[:, words.shape[1]//2:] = (7 * mixed[:, words.shape[1]//2:] + 11) % plant.modulus
    inconsistent, _ = identify(mixed, role.period)
    return dict(draw=draw, candidate_count=candidates_seen, identified=decoder is not None,
                verified=bool(passed), exact=bool(exact), decoder=astuple(decoder) if decoder else None,
                approved=approved, gain=gain, losses=losses, charged=charged,
                opaque_verified=bool(opaque_passed), mixed_identified=inconsistent is not None)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, list(pool.map(case, ROSTER)))
