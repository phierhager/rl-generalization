"""Instrument the signed misdirected shear release and verify its source history."""

import argparse
import json
from csv import DictReader
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import delayed_motion_witness_study as study


def replay():
    path = study.prior.ROOT / 'wide_transfer/delayed-motion-witness-independent-replays.csv'
    with path.open(newline='') as source:
        expected, = (row for row in DictReader(source) if row['cohort'] == 'adverse_release')
    identity = expected['family'], expected['law'], int(expected['draw'])
    if identity[:2] != (study.SHEAR, 'misdirected'):
        raise ValueError('need the verified misdirected shear draw')
    probes = study.prior.challenge.cue
    original_probe, original_reset = probes.sequence_probe, probes.authenticated_reset
    captures = []

    def record_probe(trials, actor, mode, commands):
        def traced_reset(world, reader, policy, chosen_mode, floor, score):
            trial, value, charge, verified = original_reset(world, reader, policy, chosen_mode, floor, score)
            used = [command for _, command, _ in trial.trace]
            task = world.task
            pairs = sum(age >= 31 and left == task.redirect and right == task.repeated
                        for age, (left, right) in enumerate(zip(used, used[1:]), start=1))
            captures.append(dict(mode=chosen_mode, applied_late_fault_pairs=pairs, charge=charge,
                                 control_pressure=task.control_pressure, repair_pressure=task.repair_pressure,
                                 failure_age=task.failure, raw=value, valid=verified))
            return trial, value, charge, verified

        with patch.object(probes, 'authenticated_reset', traced_reset):
            return original_probe(trials, actor, mode, commands)

    with patch.object(probes, 'sequence_probe', record_probe):
        outcome = study.case(identity)
    raw = (json.dumps(outcome, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n').encode()
    if sha256(raw).hexdigest() != expected['sha256']:
        raise ValueError('instrumentation did not reproduce the signed trial')
    if len(captures) != 6 or not all(row['valid'] and row['applied_late_fault_pairs'] for row in captures):
        raise ValueError('require the six authenticated checks that exercised the delayed command pair')
    return [dict(row, draw=identity[2], check=index, sha256=expected['sha256'])
            for index, row in enumerate(captures)]


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, required=True)
    write_csv(cli.parse_args().output, replay())
