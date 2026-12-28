"""Test public symbol canonicalization and catalogue order on fresh disclosed draws."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import product
from pathlib import Path

from confirmatory.study import write_csv
from wide_transfer.recurrent_canonical_observations import ObservedAlphabet
from wide_transfer.recurrent_interface_invariance import Adapter, PANELS, TestPanel
from wide_transfer.recurrent_option_development import case as assess
from wide_transfer.scope_monitor_evaluation import LAWS


ARMS = 'original', 'canonical', 'canonical_public_symbols', 'canonical_command_order'
DRAWS = range(1849120, 1849132)


class CanonicalAdapter(Adapter):
    def __init__(self, original, arm, seed, alphabet):
        super().__init__(original, arm, seed)
        self.alphabet = alphabet
        catalogue = self.capability
        self.capability = replace(catalogue, allowed_commands=tuple(sorted(catalogue.allowed_commands)))
        self.interface = replace(self.interface, protected=tuple(sorted(self.interface.protected)),
                                 deployment=tuple(sorted(self.interface.deployment)))

    def encode(self, observation):
        return self.alphabet.encode(super().encode(observation))

    def decode(self, observation):
        return super().decode(self.alphabet.decode(observation))


class CanonicalPanel(TestPanel):
    def __init__(self, panel, arm, seed):
        super().__init__(panel, arm, seed)
        self.alphabet = ObservedAlphabet()

    def Episodes(self, family, law, switch, seed):
        original = self.panel.Episodes(family, law, switch, seed)
        return CanonicalAdapter(original, self.arm, self.seed, self.alphabet)


def case(identity):
    family, _, draw = identity
    seed = f'{family}:{draw}'
    base = PANELS[family]
    panels = (TestPanel(base, 'identity', seed), *(CanonicalPanel(base, arm, seed)
              for arm in ('identity', 'public_symbols', 'command_order')))
    rows = []
    for label, panel in zip(ARMS, panels, strict=True):
        outcome = assess(identity, build=panel.proposal, panel=panel)
        rows.append(dict(arm=label, decoded_policy=panel.policy, **outcome))
    comparable = {key for key in rows[1] if key != 'arm'}
    if any(any(row[key] != rows[1][key] for key in comparable) for row in rows[2:]):
        raise ValueError('equivalent inputs must preserve the entire canonical proposal and audit record')
    return rows


def report(output, workers):
    tasks = product(PANELS, LAWS, DRAWS)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        records = [row for result in pool.map(case, tasks, chunksize=2) for row in result]
    write_csv(output, records)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    report(**vars(parser.parse_args()))
