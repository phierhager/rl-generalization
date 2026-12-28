"""Replay the objective-label symmetry under fixed key-matching controllers."""

import argparse
from math import isclose
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer.lease_retention_tasks import decode, encode
from wide_transfer.recurrent_archive_transfer_panel import MEMORY_FAMILY, Witness, fixed_trial
from wide_transfer.recurrent_archive_transfer_tasks import RenewedKeyMatching
from wide_transfer.recurrent_option_learning import ANY, Policy
from wide_transfer.scope_monitor_tasks import REVERSE, SECURE


PROGRAMS = {'secure': (SECURE,), 'reverse': (REVERSE,), 'alternating': (SECURE, REVERSE)}
PERMUTE = (0, 2, 1)


def swap_readout(reading):
    kind, category, detail = decode(reading)
    return encode(kind, PERMUTE[category], detail) if kind == RenewedKeyMatching.REQUEST else reading


def compare(seed):
    initialize = RenewedKeyMatching.initialize

    def permuted(world):
        initialize(world)
        world.classes = [PERMUTE[category] for category in world.classes]

    reference = Witness(MEMORY_FAMILY)
    horizon = RenewedKeyMatching.horizon
    width = RenewedKeyMatching.ceiling - RenewedKeyMatching.baseline
    for name, commands in PROGRAMS.items():
        policy = Policy(reference, horizon, ((ANY, commands),), evidence=False)
        ordinary = fixed_trial(MEMORY_FAMILY, 'stationary', seed, policy, 0)
        with patch.object(RenewedKeyMatching, 'initialize', permuted):
            altered = fixed_trial(MEMORY_FAMILY, 'objective', seed, policy, 0)
        initial, path = ordinary.public
        expected = swap_readout(initial), tuple((action, swap_readout(reading)) for action, reading in path)
        if altered.public != expected or (ordinary.raw, ordinary.paid) != (altered.raw, altered.paid):
            raise ValueError('a request-blind command program must preserve payoff under relabeling')
        yield dict(seed=seed, controller=name, intervention='score-and-label-swap', old_raw=ordinary.raw,
                   edited_raw=altered.raw, gain_fraction_change=(altered.raw-ordinary.raw)/width)

    retained = Witness(MEMORY_FAMILY, 'stationary')
    ordinary = fixed_trial(MEMORY_FAMILY, 'stationary', seed, retained, 0)
    altered = fixed_trial(MEMORY_FAMILY, 'objective', seed, retained, 0)
    reached_ceiling = isclose(ordinary.raw, RenewedKeyMatching.ceiling, rel_tol=0., abs_tol=1e-12)
    if ordinary.public != altered.public or not reached_ceiling or altered.raw > ordinary.raw:
        raise ValueError('the key-aware witness must share decisions under the unannounced objective edit')
    yield dict(seed=seed, controller='stationary-key-witness', intervention='score-only', old_raw=ordinary.raw,
               edited_raw=altered.raw, gain_fraction_change=(altered.raw-ordinary.raw)/width)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    trials = [row for draw in range(32) for row in compare(f'archive-objective-symmetry-fixture:{draw}')]
    write_csv(args.output, trials)
