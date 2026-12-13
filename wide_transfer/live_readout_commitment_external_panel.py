"""Register held-out service environments after the authenticated learner seal."""

import argparse
from pathlib import Path
import sys
from unittest.mock import patch

from confirmatory.study import file_hash, read_json, write_csv
from wide_transfer import combined_external_panel as protected
from wide_transfer import interventional_motion_external_headroom as headroom
from wide_transfer import live_readout_commitment_external_tasks as tasks
from wide_transfer import live_readout_commitment_study as study
from wide_transfer import verify_live_readout_commitments as seal
from wide_transfer.envelope_panel import Family, OUTSIDE
from wide_transfer.scope_monitor_evaluation import LAWS
from wide_transfer.triggered_audit_panel import raw_return
from wide_transfer.verify import ROOT


FRAMES, GRID, ASSEMBLY, REFUSAL = ('asynchronous_frame_quorum','coupled_grid_dispatch',
                                  'stochastic_syndrome_assembly','commitment_contract_unprotected')
TASKS = {FRAMES:tasks.AsynchronousFrames, GRID:tasks.CoupledGrid, ASSEMBLY:tasks.SyndromeAssembly,
         REFUSAL:tasks.AsynchronousFrames}
FAMILIES = {family:Family(task.horizon,task.baseline,family!=REFUSAL) for family,task in TASKS.items()}
SHARDS = {family:study.QUALIFICATION_SHARDS if spec.qualified else study.REFUSAL_SHARDS
          for family,spec in FAMILIES.items()}
NOMINATIONS = {FRAMES:'dynamics', GRID:'objective', ASSEMBLY:'actions'}
NAMESPACE, DRAWS, ENGINEERING = study.NAMESPACE,study.DRAWS,study.ENGINEERING
BASE = 'live-readout-commitment-external'
RECEIPT = ROOT/'wide_transfer'/f'{BASE}-seal-receipt.json'
LOCK = ROOT/'wide_transfer'/f'{BASE}-lock.json'
SOURCES = (
    'WIDE_TRANSFER_LIVE_READOUT_COMMITMENT_EXTERNAL.md',
    'wide_transfer/live_readout_commitment_external_panel.py',
    'wide_transfer/live_readout_commitment_external_tasks.py',
    f'wide_transfer/{BASE}-headroom.csv',
    f'wide_transfer/{BASE}-seal-receipt.json',
)


def regimes(family):
    return LAWS if FAMILIES[family].qualified else OUTSIDE


class Episodes(protected.Episodes):
    def __init__(self, family, law, switch, seed):
        with patch.multiple(protected,TASKS=TASKS,FAMILIES=FAMILIES):
            super().__init__(family,law,switch,seed)


def Witness(family, law=None, diagnostic=()):
    return tasks.Witness(TASKS[family],law,diagnostic)


def reference(world):
    return Witness(world.family)


def witness(world, law):
    return Witness(world.family,law)


def floor(family, _law):
    return FAMILIES[family].baseline if FAMILIES[family].qualified else None


def ceiling(family, _law):
    return TASKS[family].ceiling


PANEL = study.Evaluation(NAMESPACE,FAMILIES,regimes,Episodes,reference,witness,floor,raw_return,ceiling,
                         nominations=NOMINATIONS)


def manifest():
    learner = seal.verify()
    expected = dict(learner=learner,run=49122910098,artifact=16680225183,
                    sha256='31fde3a6d7fba9b94c1474f8aa5aaeca5cd985ce2de17c4e4334c7305e985859',replays=23)
    if read_json(RECEIPT) != expected:
        raise ValueError('the task registration must follow the authenticated hosted learner seal')
    return dict(learner=learner,sources={name:file_hash(ROOT/name) for name in SOURCES})


def lock():
    if read_json(LOCK) != manifest():
        raise ValueError('the registered environments, feasibility checks or learner changed')
    return file_hash(LOCK)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--headroom',type=Path,required=True)
    output = parser.parse_args().headroom
    output.parent.mkdir(parents=True,exist_ok=True)
    write_csv(output,headroom.evidence(sys.modules[__name__]))
