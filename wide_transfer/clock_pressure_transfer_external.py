"""Register the external clock and pressure panel after authenticating the hosted learner seal."""

import argparse
from contextlib import contextmanager
from functools import cache
from importlib import import_module
from itertools import product
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

from confirmatory.study import file_hash, read_json, write_csv
from wide_transfer import evidence_selected_qualification as witnesses
from wide_transfer import clock_pressure_transfer_external_tasks as tasks
from wide_transfer import clock_pressure_transfer_runner as frozen_study
from wide_transfer import public_cue_transfer_external_panel as template
from wide_transfer import verify_clock_pressure_transfer as frozen
from wide_transfer.envelope_panel import Family, OUTSIDE
from wide_transfer.verify import ROOT


@contextmanager
def registration(design):
    with frozen_study.registration(design):
        finish = frozen_study.harness.verdict

        def shared_report(rows):
            named = [
                dict(row, **{f'{phase}_lift_vs_full_fit': row[f'{phase}_lift_vs_spread_full']
                             for phase in ('early', 'sampled', 'final', 'cumulative')})
                if row['family'] != design.REFUSAL else row
                for row in rows
            ]
            return finish(named)

        with patch.object(frozen_study.harness, 'verdict', shared_report):
            yield


study = SimpleNamespace(**dict(vars(frozen_study), registration=registration))
BASE = 'clock-pressure-transfer-external'
TASKS, NOMINATIONS, REFUSAL = tasks.TASKS, tasks.NOMINATIONS, tasks.REFUSAL
FAMILIES = {name: Family(task.horizon, task.baseline, name != REFUSAL) for name, task in TASKS.items()}
LOCK = ROOT / f'wide_transfer/{BASE}-lock.json'
RECEIPT = ROOT / f'wide_transfer/{BASE}-seal-receipt.json'
EXPECTED_SEAL = {"artifact": 16933943731, "commit": "f618016c9a1db57af132bae0649ca0b788f4c8ac", "learner": "82c4032df784d72991a254c813cdc600daa2656c47b45b9048fe66feb25868a9", "payload_sha256": "44b899bf7006401a4df285063a3439afb583ad00891d397ba37fae6dacd12126", "replays": 89, "run": 49657155945, "sha256": "01ca2337d504521c0f9c412309fcff77285469ea844e06b2e8d53e168259473e"}
SOURCES = (
    'WIDE_TRANSFER_CLOCK_PRESSURE_TRANSFER_EXTERNAL.md',
    '.github/workflows/wide-transfer-clock-pressure-transfer-external.yml',
    'wide_transfer/clock_pressure_transfer_external.py',
    'wide_transfer/clock_pressure_transfer_external_tasks.py',
    'wide_transfer/verify_clock_pressure_transfer_external_report.py',
    f'wide_transfer/{BASE}-headroom.csv',
    f'wide_transfer/{BASE}-payout-check.csv',
    f'wide_transfer/{BASE}-seal-receipt.json',
)
reference, witness = template.reference, template.witness


class Episodes(template.Episodes):
    def __init__(self, family, law, switch, seed):
        with patch.multiple(template, TASKS=TASKS, FAMILIES=FAMILIES):
            super().__init__(family, law, switch, seed)


def regimes(family):
    return witnesses.LAWS if FAMILIES[family].qualified else OUTSIDE


def ceiling(family, _law):
    return TASKS[family].ceiling


def manifest():
    learner = frozen.verify()
    if read_json(RECEIPT) != EXPECTED_SEAL or learner != EXPECTED_SEAL['learner']:
        raise ValueError('authenticate the hosted learner before registering an external roster')
    return dict(learner=learner, sources={name: file_hash(ROOT / name) for name in SOURCES})


@cache
def lock():
    if read_json(LOCK) != manifest():
        raise ValueError('the sealed learner, task roster, or registration changed')
    return file_hash(LOCK)


def matrix(shards=study.SHARDS):
    lock()
    return [dict(task=family, law=law, shard=shard) for family in FAMILIES
            for law, shard in product(regimes(family), range(shards))]


def roster(family, law, shard, engineering=False):
    if family not in FAMILIES or law not in regimes(family) or not 0 <= shard < study.SHARDS:
        raise ValueError('use the registered task, law and shard')
    selected = (study.ENGINEERING,) if engineering else study.DRAWS[shard::study.SHARDS]
    return [(family, law, draw) for draw in selected]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--headroom', required=True, type=Path)
    cli.add_argument('--payout-check', required=True, type=Path)
    args = cli.parse_args()
    with patch.multiple(template, TASKS=TASKS, FAMILIES=FAMILIES):
        template.check_protection()
    write_csv(args.headroom, witnesses.headroom(import_module(__spec__.name)))
    write_csv(args.payout_check, list(tasks.payout_check()))


if __name__ == '__main__':
    if sys.argv[1:2] == ['--design']:
        with patch.object(frozen_study.comparator, 'registration', registration):
            frozen_study.comparator.main()
    else:
        main()
