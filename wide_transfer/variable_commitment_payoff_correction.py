"""Register a corrected-payoff replication of the two affected families."""

import argparse
from importlib import import_module
from itertools import product
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import file_hash, read_json, write_csv
from wide_transfer import evidence_selected_qualification as witnesses
from wide_transfer import public_cue_transfer_external_panel as template
from wide_transfer import variable_commitment_payoff_correction_runner as study
from wide_transfer import variable_commitment_payoff_correction_tasks as tasks
from wide_transfer import variable_commitment_transfer_external as original
from wide_transfer.envelope_panel import Family, OUTSIDE
from wide_transfer.verify import ROOT


BASE = 'variable-commitment-payoff-correction'
TASKS, NOMINATIONS, REFUSAL = tasks.TASKS, tasks.NOMINATIONS, tasks.REFUSAL
FAMILIES = {name: Family(task.horizon, task.baseline, name != REFUSAL) for name, task in TASKS.items()}
LOCK = ROOT / f'wide_transfer/{BASE}-lock.json'
ORIGINAL_PROOF = ROOT / 'wide_transfer/variable-commitment-transfer-external-verification.json'
SOURCES = (
    'WIDE_TRANSFER_VARIABLE_COMMITMENT_PAYOFF_CORRECTION.md', 'WIDE_TRANSFER_VARIABLE_COMMITMENT_TRANSFER_EXTERNAL_RESULTS.md',
    f'.github/workflows/wide-transfer-{BASE}.yml', 'wide_transfer/variable_commitment_payoff_correction.py',
    'wide_transfer/variable_commitment_payoff_correction_tasks.py', 'wide_transfer/variable_commitment_payoff_correction_runner.py',
    'wide_transfer/verify_variable_commitment_payoff_correction_report.py', f'wide_transfer/{BASE}-headroom.csv',
    f'wide_transfer/{BASE}-payout-check.csv', ORIGINAL_PROOF.relative_to(ROOT).as_posix(),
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
    registration = original.lock()
    proof = read_json(ORIGINAL_PROOF)
    if (proof['registration'] != registration or proof['report'] != 16914194794
            or proof['shards'] != 240 or proof['matched_draws'] != 15360
            or proof['histories'] != 93 or proof['byte_exact'] != proof['histories']):
        raise ValueError('authenticate the scoring-defect run before replicating the affected families')
    return dict(preceding=registration, sources={name: file_hash(ROOT / name) for name in SOURCES})


def lock():
    if read_json(LOCK) != manifest():
        raise ValueError('the original learner, payoff correction or replication settings changed')
    return file_hash(LOCK)


def matrix(shards=study.SHARDS):
    lock()
    return [dict(task=family, law=law, shard=shard) for family in FAMILIES
            for law, shard in product(regimes(family), range(shards))]


def roster(family, law, shard, engineering=False):
    if family not in FAMILIES or law not in regimes(family) or not 0 <= shard < study.SHARDS:
        raise ValueError('select a registered replication condition and shard')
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
