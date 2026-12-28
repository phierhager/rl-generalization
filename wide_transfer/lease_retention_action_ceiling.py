"""Bound stationary gain from the number of commands the initial class can change."""

import argparse
from math import ceil
from pathlib import Path

from confirmatory.study import read_csv, write_csv
from wide_transfer.guarded_transfer import OPERATIONAL
from wide_transfer.lease_retention_panel import Episodes, MECHANISMS, ROOT
from wide_transfer.lease_retention_tasks import SaltwaterIntrusion, VehicleCrossing
from wide_transfer.observed_decision_transfer import bank


ALARM_LIMIT = .05
# A crossing can deliver one success. A bypass pump can draw .91 through
# each of two branches at .69 strength, and each head is at most one.
BOUNDS = {
    VehicleCrossing: (1., 20.),
    SaltwaterIntrusion: (2 * .91 * .69, 15.5),
}


def report(output):
    witness_file = ROOT / 'wide_transfer' / 'lease-retention-headroom.csv'
    witnesses = {row['family']: float(row['gain_lower']) for row in read_csv(witness_file) if row['law'] == 'stationary'}
    rows = []
    for family, task in MECHANISMS.items():
        if task not in BOUNDS:
            continue
        world = Episodes(family, 'stationary', 0, 'stationary-class-bound')
        try:
            command_cap = len({age for age, _ in bank(world.interface, 'stationary-class-bound')})
        finally:
            world.close()
        reward_per_change, scale = BOUNDS[task]
        class_limit = min(1., command_cap * reward_per_change / scale)
        offered_bound = OPERATIONAL * task.width * ((1 - ALARM_LIMIT) * class_limit + ALARM_LIMIT)
        lower = witnesses[family]
        needed = {}
        for target in (.8, .9):
            required_share = max(0., (target * lower / (OPERATIONAL * task.width) - ALARM_LIMIT) / (1 - ALARM_LIMIT))
            needed[f'min_changes_{int(target * 100)}'] = ceil(required_share * scale / reward_per_change)
        rows.append(dict(family=family, command_cap=command_cap, witness_gain_lower=lower, oracle_ceiling_gain=task.width,
                         initial_gain_ceiling_fraction=class_limit, offered_gain_upper=offered_bound,
                         oracle_fraction_upper=offered_bound / lower, **needed))
    write_csv(output, rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    report(parser.parse_args().output)
