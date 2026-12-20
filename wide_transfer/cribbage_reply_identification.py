"""Bound what pegging readback and terminal returns identify about a remapped reply."""

import argparse
from collections import Counter
from itertools import permutations
from math import floor, fsum
from pathlib import Path

import numpy as np

from confirmatory.study import write_csv
from wide_transfer.lease_retention_tasks import DRIVE
from wide_transfer.live_selective_serial_recovery_external_tasks import PublicCribbage, native_merits
from wide_transfer.scope_monitor_tasks import KEEP, SECURE


PACKETS, GRADES = 192, (.985, 1.)
REPLY_MAPS = tuple(permutations(range(3)))
LOT_COUNT = PublicCribbage.lots


def payoff_table():
    return np.array([native_merits(packet, 'stationary') for packet in range(PACKETS)]).reshape(PACKETS, 3, 3)


def compatible_upper(payoffs, scale):
    """Count the episodes whose rounded-down loss can still earn the archive floor."""
    cutoff = round(LOT_COUNT * (1. - GRADES[0]) * scale)
    cells = Counter(max(0, floor((1. - payoff) * scale - 1.e-10)) for payoff in payoffs)
    kept = {loss: count for loss, count in cells.items() if loss <= cutoff}
    population = {0: 1}
    for _ in range(LOT_COUNT):
        next_counts = Counter()
        for total, old in population.items():
            for loss, count in kept.items():
                if total + loss <= cutoff:
                    next_counts[total + loss] += old * count
        population = next_counts
    return sum(population.values()) / PACKETS**LOT_COUNT


def calculate():
    table = payoff_table()
    rows = np.arange(PACKETS)
    first, reply = divmod(table.reshape(PACKETS, 9).argmax(axis=1), 3)
    robust = table.mean(axis=2).max(axis=1).mean()
    for binding in REPLY_MAPS:
        returned = table[rows, first, np.take(binding, reply)]
        coarse, fine = (compatible_upper(returned, scale) for scale in (10_000, 100_000))
        any_loss = (returned >= 1. - LOT_COUNT * (1. - GRADES[0])).mean() ** LOT_COUNT
        exact_maximizers = (returned == 1.).mean() ** LOT_COUNT
        if not exact_maximizers <= fine + 1.e-14 <= min(coarse, any_loss) + 2.e-14:
            raise ValueError('rounded loss counts must bound the undergraded return compatibility')
        yield dict(actual_reply_permutation='-'.join(map(str, binding)), archived_gain=returned.mean(),
                   robust_gain_unobserved_reply=robust, minimum_compatible_probability=exact_maximizers,
                   maximum_compatible_probability=fine, coarse_upper=coarse, one_lot_upper=any_loss,
                   one_audit_charge=PublicCribbage.horizon + 1)


class ReplyEdit(PublicCribbage):
    """Change the hidden reply after the native first-command readback."""

    def __init__(self, seed, reply_map):
        super().__init__(seed, 'actions')
        self.reply_map = reply_map

    def update(self, command, regime, active):
        site = self.schedule.get(self.age)
        if active and regime == 'actions' and site is not None and site[2] and command in self.options:
            command = self.options[self.reply_map[self.options.index(command)]]
        super().update(command, regime, active)


def play(seed, permutation, table):
    task = ReplyEdit(seed, permutation)
    read = task.reset('actions', True, (0., 0.), (False, False))
    public, costs = [], []
    for _ in range(task.horizon):
        if read == 0:
            command = KEEP
        elif 1 <= read <= PACKETS:
            first, _ = divmod(int(table[read - 1].argmax()), 3)
            command = task.options[first]
        else:
            packet, observed = divmod(read - 200, 4)
            lead, second = divmod(int(table[packet].argmax()), 3)
            if observed != lead:
                raise ValueError('the first physical command must be disclosed identically in each law')
            command = task.options[second]
            _, _, _, grade = task.schedule[task.age]
            costs.append(grade * table[packet, lead, permutation[second]])
        delivered = DRIVE[command == SECURE] if command in DRIVE else command
        following, returned, done = task.step(delivered, 'actions', True)
        public.append((read, delivered, following, done))
        read = following
        if done:
            exact = task.baseline + task.width * fsum(costs) / LOT_COUNT
            if len(costs) != LOT_COUNT or abs(returned - exact) > 1.e-12:
                raise ValueError('direct native replay disagrees with remapped payoff enumeration')
            return public, returned
    raise ValueError('the reply trace must complete')


def verify_readback():
    table = payoff_table()
    for draw in range(8):
        seed = f'cribbage-reply-identification-fixture:{draw}'
        results = [play(seed, binding, table) for binding in REPLY_MAPS]
        if any(trace != results[0][0] for trace, _ in results[1:]):
            raise ValueError('the reply edit changed a public trace before terminal reward')
        if any(results[0][1] <= value for _, value in results[1:]):
            raise ValueError('the anchor training replay must exercise each reply alias')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    verify_readback()
    write_csv(args.output, list(calculate()))
