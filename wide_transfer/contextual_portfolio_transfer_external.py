"""Register the contextual portfolio panel after authenticating the hosted seal."""

import argparse
from importlib import import_module
from itertools import product
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import file_hash, read_json, write_csv
from wide_transfer import contextual_portfolio_transfer_external_tasks as tasks
from wide_transfer import contextual_portfolio_transfer_runner as study
from wide_transfer import evidence_selected_qualification as witnesses
from wide_transfer import public_cue_transfer_external_panel as template
from wide_transfer import verify_contextual_portfolio_transfer as frozen
from wide_transfer.envelope_panel import Family, OUTSIDE
from wide_transfer.verify import ROOT


BASE = 'contextual-portfolio-transfer-external'
TASKS, NOMINATIONS, REFUSAL = tasks.TASKS, tasks.NOMINATIONS, tasks.REFUSAL
FAMILIES = {name: Family(task.horizon, task.baseline, name != REFUSAL) for name, task in TASKS.items()}
LOCK = ROOT / f'wide_transfer/{BASE}-lock.json'
RECEIPT = ROOT / f'wide_transfer/{BASE}-seal-receipt.json'
EXPECTED_SEAL = {'artifact': 16904552271,
 'commit': '8470748837f508c332a6ee9420eb9480f2d7a0ea',
 'learner': '0959bb77c9dfbdd7d7f366eb53cd8d4372089f09320a500ca99791a06d1447dd',
 'payload_sha256': '73faf01f08f28bd10a066af7daa2d867bfae5219829cd011af7593f403e827d0',
 'replays': 79,
 'run': 49590222802,
 'sha256': '7aa7317813981bda0fe3c9b48014a24a1ca97f07258f52c2101bbf3fe76bf2ff'}
SOURCES = (
    'WIDE_TRANSFER_CONTEXTUAL_PORTFOLIO_TRANSFER_EXTERNAL.md', '.github/workflows/wide-transfer-contextual-portfolio-transfer-external.yml',
    'wide_transfer/contextual_portfolio_transfer_external.py', 'wide_transfer/contextual_portfolio_transfer_external_tasks.py',
    'wide_transfer/verify_contextual_portfolio_transfer_external_report.py', f'wide_transfer/{BASE}-headroom.csv',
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
        raise ValueError('authenticate the learner seal before registering the external roster')
    return dict(learner=learner, sources={name: file_hash(ROOT / name) for name in SOURCES})


def lock():
    if read_json(LOCK) != manifest():
        raise ValueError('the sealed learner, environments or registration changed')
    return file_hash(LOCK)


def matrix(shards=study.SHARDS):
    lock()
    return [dict(task=family, law=law, shard=shard) for family in FAMILIES
            for law, shard in product(regimes(family), range(shards))]


def roster(family, law, shard, engineering=False):
    if family not in FAMILIES or law not in regimes(family) or not 0 <= shard < study.SHARDS:
        raise ValueError('use the registered family, law and shard')
    selected = (study.ENGINEERING,) if engineering else study.DRAWS[shard::study.SHARDS]
    return [(family, law, draw) for draw in selected]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--headroom', required=True, type=Path)
    args = cli.parse_args()
    with patch.multiple(template, TASKS=TASKS, FAMILIES=FAMILIES):
        template.check_protection()
    write_csv(args.headroom, witnesses.headroom(import_module(__spec__.name)))


if __name__ == '__main__':
    main()
