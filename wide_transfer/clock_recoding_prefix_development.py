"""Compare complete and metered short calibration traces under fresh recodings."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from random import Random
from unittest.mock import patch

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import checked_completion_external as disclosed
from wide_transfer import clock_context_motion as coded
from wide_transfer import clock_recoding_development as previous
from wide_transfer import evidence_selected_control as evidence
from wide_transfer.envelope_learner import DeadlineController


DRAWS = range(257000, 257032)
MODULI = 65537, 78643, 98317, 104729
CALM, BURST, CYCLES = 12, 12, 4


class Prefix:
    guards, table = {}, {}

    def __init__(self, actor, horizon, cutoff):
        self.actor, self.representation = actor, actor.representation
        self.fallback, self.horizon, self.cutoff = actor.fallback, horizon, cutoff

    def action(self, context, remaining, abort=False):
        if abort or self.horizon - remaining >= self.cutoff:
            return self.fallback
        return self.actor.action(context, remaining)


def acquire(seed, *, cutoff=None):
    world = disclosed.Episodes(previous.FAMILY, 'observation', 0, f'{seed}:comparison')
    try:
        reference, capability = disclosed.reference(world), world.pressure_capability()
        commands = tuple(sorted(set(capability.allowed_commands) - {reference.fallback}))
        horizon = world.interface.horizon
        trials = evidence.Trials(world, capability, (CALM + BURST) * (horizon + 1),
                                 world.baseline, lambda _: world.raw)
        def actor(policy):
            return DeadlineController(Prefix(policy, horizon, cutoff) if cutoff is not None else policy)

        with patch.object(world, 'discovery_scope', True):
            calm = trials.gather(actor(reference), CALM, 'neutral_clock_range')
            driven = []
            for index in range(BURST):
                burst = coded.motion.Burst(commands, f'{seed}:excitation:{index}', reference.fallback)
                outcome = trials.sample(actor(burst), 'excited_clock_range')
                if outcome is None:
                    break
                driven.append(outcome)
        if not trials.clean or len(calm) + len(driven) != CALM + BURST:
            raise ValueError('the old sensor chart pilot must verify every scheduled neutral episode')
        words = [evidence.words_and_commands(trial, include_terminal=True)[0][:-1] for trial, _ in calm + driven]
        return np.asarray(words), world.spent
    finally:
        world.close()


def fixture(draw):
    seed = f'metered-affine-clock-disclosed:{draw}'
    old, _ = previous.collect('stationary', f'{seed}:archive', 0, 8)
    learned = coded.roles(old)
    if learned is None:
        raise ValueError('archive clock must come from authenticated examples')
    raw_full, full_charge = acquire(seed)
    raw_short, short_charge = acquire(seed, cutoff=CYCLES * learned.period)
    if not np.array_equal(raw_full[:, :raw_short.shape[1]], raw_short):
        raise ValueError('explicit protected prefix must match the corresponding paid full history prefix')
    validation, validation_charge = previous.collect('observation', f'{seed}:verification', 0, 8)
    plant = disclosed.TASKS[previous.FAMILY]
    multiplier = pow(plant.scale, -1, plant.modulus)
    full, short, held = (((words - plant.offset) * multiplier) % plant.modulus
                         for words in (raw_full, raw_short, validation))
    random = Random(seed)
    modulus = MODULI[draw % len(MODULI)]
    scale = random.randrange(1, modulus)
    while np.gcd(scale, modulus) != 1:
        scale = random.randrange(1, modulus)
    offset = random.randrange(modulus)
    recoded = (scale * held + offset) % modulus
    rows = []
    for label, evidence_words, charged in (('short', short, short_charge), ('full', full, full_charge)):
        decoder, proposed = previous.identify((scale * evidence_words + offset) % modulus, learned.period)
        passed = previous.verified(decoder, recoded, learned)
        rows.append(dict(draw=draw, arm=label, modulus=modulus, candidates=proposed,
                         validated=bool(passed), equivalent=bool(passed and np.unique(decoder.decode(recoded) - held).size == 1),
                         calibration_interactions=charged, verification_interactions=validation_charge,
                         readings=evidence_words.size))
    return rows


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=6) as workers:
        write_csv(args.output, [row for pair in workers.map(fixture, DRAWS) for row in pair])
