"""Register the environments selected after verifying the hosted learner seal."""

import argparse
from pathlib import Path
import sys
from unittest.mock import patch

from confirmatory.study import file_hash, read_json, write_csv
from wide_transfer import combined_external_panel as protected
from wide_transfer import interventional_motion_external_headroom as headroom
from wide_transfer import readout_response_window_external_tasks as tasks
from wide_transfer import readout_response_window_study as study
from wide_transfer.envelope_panel import Family, OUTSIDE
from wide_transfer.lease_retention_tasks import DRIVE
from wide_transfer.panel import FALLBACK
from wide_transfer.scope_monitor_evaluation import LAWS
from wide_transfer.scope_monitor_tasks import KEEP, REVERSE
from wide_transfer.triggered_audit_panel import raw_return
from wide_transfer.verify import ROOT
from wide_transfer.verify_readout_response_window import verify


ESCROW, THERMAL, CUSTODY, REFUSAL = (
    'two_stage_escrow_settlement', 'hybrid_thermal_valve_trim', 'sparse_custody_settlement', 'reply_contract_unprotected')
TASKS = {ESCROW: tasks.TwoStageEscrow, THERMAL: tasks.ThermalValveTrim,
         CUSTODY: tasks.SparseCustodySettlement, REFUSAL: tasks.SparseCustodySettlement}
FAMILIES = {family: Family(task.horizon, task.baseline, family != REFUSAL) for family, task in TASKS.items()}
SHARDS = {family: study.QUALIFICATION_SHARDS if spec.qualified else study.REFUSAL_SHARDS
          for family, spec in FAMILIES.items()}
NOMINATIONS = dict.fromkeys((ESCROW, THERMAL, CUSTODY), 'dynamics')
NAMESPACE, DRAWS, ENGINEERING = study.NAMESPACE, study.DRAWS, study.ENGINEERING
BASE = 'readout-response-window-external'
RECEIPT = ROOT/'wide_transfer'/f'{BASE}-seal-receipt.json'
LOCK = ROOT/'wide_transfer'/f'{BASE}-lock.json'
SOURCES = (
    'WIDE_TRANSFER_READOUT_RESPONSE_WINDOW_EXTERNAL.md',
    'wide_transfer/readout_response_window_external_panel.py',
    'wide_transfer/readout_response_window_external_tasks.py',
    f'wide_transfer/{BASE}-headroom.csv',
    f'wide_transfer/{BASE}-seal-receipt.json',
)


def regimes(family):
    return LAWS if FAMILIES[family].qualified else OUTSIDE


class Episodes(protected.Episodes):
    def __init__(self, family, law, switch, seed):
        with patch.multiple(protected, TASKS=TASKS, FAMILIES=FAMILIES):
            super().__init__(family, law, switch, seed)


class Witness:
    """Use known mechanics and the exact information delivered to a public controller."""

    fallback, guards, table = FALLBACK, {}, {}

    def __init__(self, family, law=None, diagnostic=()):
        self.family, self.law, self.diagnostic = family, law, diagnostic
        self.task = TASKS[family]
        self.representation = self

    def start(self, observation):
        return 0, observation, (None, None), None

    def advance(self, state, action, observation):
        age, cue, values, pending = state
        age += 1
        if not self.law or self.diagnostic:
            return age, observation, values, pending
        if cue in self.task.source_cues:
            source = self.task.source_cues.index(cue)
            if action == self.task.requests[source]:
                pending = source, age-1
        if age % self.task.period == 0:
            values, pending = (None, None), None
        if pending is not None and observation in self.task.report_tokens:
            source, issued = pending
            allowed = (2, 3) if self.law in ('dynamics', 'aliased', 'misdirected') else (1+source,)
            if age-issued in allowed:
                bit = self.task.report_tokens.index(observation) ^ (self.law == 'observation')
                values = (*values[:source], bit, *values[source+1:])
                pending = None
        return age, observation, values, pending

    def commitment(self, cue, values):
        edit = self.law == 'objective'
        left, right = values
        if self.family == ESCROW:
            if cue == self.task.authorise and left is not None:
                return DRIVE[left ^ edit]
            if cue in self.task.settle_cues and right is not None:
                return DRIVE[right ^ self.task.settle_cues.index(cue) ^ edit]
        elif self.family == THERMAL and cue in self.task.setpoints and None not in values:
            target = .38*(2*self.task.setpoints.index(cue)-1)*(-1 if edit else 1)
            burden = .65*(2*left-1)+.35*(2*right-1)
            return DRIVE[burden < target]
        elif self.family in (CUSTODY, REFUSAL) and cue in self.task.routing_cues and None not in values:
            return DRIVE[left ^ right ^ self.task.routing_cues.index(cue) ^ edit]
        return KEEP

    def action(self, state, _remaining, abort=False):
        if abort:
            return FALLBACK
        age, cue, values, _ = state
        if self.diagnostic:
            return REVERSE if age in self.diagnostic else KEEP
        if self.law is None:
            return KEEP
        if cue in self.task.source_cues:
            source = self.task.source_cues.index(cue)
            return self.task.requests[source] if values[source] is None else KEEP
        move = self.commitment(cue, values)
        return DRIVE[1-DRIVE.index(move)] if self.law == 'actions' and move in DRIVE else move


def reference(world):
    return Witness(world.family)


def witness(world, law):
    return Witness(world.family, law)


def floor(family, _law):
    return FAMILIES[family].baseline if FAMILIES[family].qualified else None


def ceiling(family, _law):
    return TASKS[family].ceiling


PANEL = study.Evaluation(NAMESPACE, FAMILIES, regimes, Episodes, reference, witness, floor, raw_return, ceiling,
                         nominations=NOMINATIONS)


def manifest():
    proof = read_json(RECEIPT)
    learner = verify()
    expected = dict(learner=learner, run=49114366481, artifact=16676656194,
                    sha256='2490916e5a391c444578036e6226209d8a5d4601641a5e8e425375e7d1142e12', replays=23)
    if proof != expected:
        raise ValueError('the task registration must follow the authenticated hosted learner seal')
    return dict(learner=learner, sources={name:file_hash(ROOT/name) for name in SOURCES})


def lock():
    if read_json(LOCK) != manifest():
        raise ValueError('the registered tasks, witnesses or sealed learner changed')
    return file_hash(LOCK)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--headroom', type=Path, required=True)
    output = parser.parse_args().headroom
    output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(output, headroom.evidence(sys.modules[__name__]))
