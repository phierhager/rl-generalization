"""Register the external contextual delay panel after authenticating the hosted learner seal."""

import argparse
from functools import cache
from importlib import import_module
from itertools import product
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import file_hash, read_json, write_csv
from wide_transfer import evidence_selected_qualification as witnesses
from wide_transfer import contextual_delay_transfer_external_tasks as tasks
from wide_transfer import contextual_delay_transfer_runner as study
from wide_transfer import public_cue_transfer_external_panel as template
from wide_transfer import verify_contextual_delay_transfer as frozen
from wide_transfer.envelope_panel import Family, OUTSIDE
from wide_transfer.verify import ROOT


BASE = 'contextual-delay-transfer-external'
TASKS, NOMINATIONS, REFUSAL = tasks.TASKS, tasks.NOMINATIONS, tasks.REFUSAL
NO_CONTEXT = tasks.NO_CONTEXT
FAMILIES = {name: Family(task.horizon, task.baseline, name != REFUSAL) for name, task in TASKS.items()}
LOCK = ROOT / f'wide_transfer/{BASE}-lock.json'
RECEIPT = ROOT / f'wide_transfer/{BASE}-seal-receipt.json'
EXPECTED_SEAL = {"artifact": 16929307905, "commit": "f323038aa5998ed81ed9670f6bea73cc9be0e6b0", "learner": "dfcff4dad023e6076f9e02213d80a212655d0d3529213384f152f59a6094d952", "payload_sha256": "e07c595ced2a9b5bd75592ebb55dad7481dcc66df743866312c17027528fc09d", "replays": 102, "run": 49646302206, "sha256": "adb45e4ec49635075a5d83d70a940506f886258a18ef2aa7a62bb0a1af01b53d"}
SOURCES = (
    'WIDE_TRANSFER_CONTEXTUAL_DELAY_TRANSFER_EXTERNAL.md',
    '.github/workflows/wide-transfer-contextual-delay-transfer-external.yml',
    'wide_transfer/contextual_delay_transfer_external.py',
    'wide_transfer/contextual_delay_transfer_external_tasks.py',
    'wide_transfer/verify_contextual_delay_transfer_external_report.py',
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
    main()
