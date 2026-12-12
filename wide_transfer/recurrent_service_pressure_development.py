"""Test joint pressure on protected service requests during blind changes."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from random import Random
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import recurrent_option_online as runner
from wide_transfer import recurrent_option_online_development as development
from wide_transfer import recurrent_option_panel as disclosed


DRAWS = range(1842480, 1842492)
original_pair = runner.monitor_pair


class ServiceRoles:
    """Use the existing role seed and apply stress before the protected reset."""

    def __init__(self, stress):
        self.stress = stress
        self.role = None
        self.requests = 0
        self.stress_losses = 0

    def random_stream(self, seed):
        stream = Random(seed)
        if seed.startswith('recurrent-online-role:'):
            self.roles = stream
            return self
        return stream

    def random(self):
        value = self.roles.random()
        if self.role is not None:
            raise ValueError('the role assignment must belong to one complete candidate request')
        self.role = value < runner.OPERATIONAL
        return value

    def pair(self, checked, reference, policy, reference_first, score, floor):
        role = self.role
        if role is None:
            raise ValueError('draw the operational role before receiving any service evidence')
        self.role = None
        args = checked, reference, policy, reference_first, score, floor
        if role or not self.stress:
            return original_pair(*args)
        native = checked.environment.environment
        catalogue = native.pressure_capability().catalogue
        native.select_pressure_mode('both')
        try:
            result = original_pair(*args)
            if not native.pressure_mode_verified('both'):
                raise ValueError('the combined service pressure failed its reset receipt')
            self.requests += 1
            self.stress_losses += result[1] < floor
            return result
        finally:
            native.select_pressure_mode(catalogue.ordinary)


def case(identity):
    rows = []
    for arm, stress in (('ordinary_service', False), ('joint_pressure_service', True)):
        roles = ServiceRoles(stress)
        with patch.object(runner, 'Random', roles.random_stream), patch.object(runner, 'monitor_pair', roles.pair):
            outcomes = development.case(identity, late_renewal=True, overlap=True, compare_lower_bounds=False,
                                        panel=disclosed)
        rows.extend(dict(arm=arm, joint_requests=roles.requests, joint_losses=roles.stress_losses, **record)
                    for record in outcomes)
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--workers', default=4, type=int)
    args = parser.parse_args()
    work = [(family, law, draw) for family, spec in disclosed.FAMILIES.items() if spec.qualified
            for law, draw in product(disclosed.regimes(family), DRAWS)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        records = [row for case_rows in pool.map(case, work, chunksize=3) for row in case_rows]
    write_csv(args.output, records)
