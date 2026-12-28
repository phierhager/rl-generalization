"""Register the families selected after validating the hosted portfolio seal."""

import argparse
import sys
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import file_hash, read_json, write_csv
from wide_transfer import combined_external_panel as protected
from wide_transfer import interventional_motion_external_headroom as headroom
from wide_transfer import observed_effect_external_study as study
from wide_transfer import observed_effect_external_tasks as tasks
from wide_transfer import observed_effect_portfolio as portfolio
from wide_transfer.envelope_panel import Family, OUTSIDE
from wide_transfer.lease_retention_tasks import DRIVE
from wide_transfer.panel import FALLBACK
from wide_transfer.scope_monitor_evaluation import LAWS
from wide_transfer.scope_monitor_tasks import KEEP, REVERSE
from wide_transfer.triggered_audit_panel import raw_return
from wide_transfer.verify import ROOT
from wide_transfer.verify_observed_effect_portfolio import verify


STENCIL, NUMERICAL_FAMILY, MEMORY_FAMILY, REFUSAL = ('irreversible_stencil', 'shuttered_drift_capture',
                                                       'late_specification_sampling', 'late_sampling_unprotected')
TASKS = {STENCIL: tasks.IrreversibleStencil, NUMERICAL_FAMILY: tasks.ShutteredDriftCapture,
         MEMORY_FAMILY: tasks.LateSpecificationSampling, REFUSAL: tasks.LateSpecificationSampling}
FAMILIES = {family: Family(task.horizon, task.baseline, family != REFUSAL) for family, task in TASKS.items()}
SHARDS = {family: study.QUALIFICATION_SHARDS if spec.qualified else study.REFUSAL_SHARDS for family, spec in FAMILIES.items()}
NOMINATIONS = {STENCIL: 'actions', NUMERICAL_FAMILY: 'dynamics', MEMORY_FAMILY: 'objective'}
NAMESPACE, DRAWS, ENGINEERING = study.NAMESPACE, study.DRAWS, study.ENGINEERING
RECEIPT = ROOT/'wide_transfer/observed-effect-external-seal-receipt.json'
LOCK = ROOT/'wide_transfer/observed-effect-external-lock.json'
SOURCES = ('WIDE_TRANSFER_OBSERVED_EFFECT_EXTERNAL.md', 'wide_transfer/observed_effect_external_panel.py',
           'wide_transfer/observed_effect_external_tasks.py', 'wide_transfer/observed-effect-external-headroom.csv',
           'wide_transfer/observed-effect-external-seal-receipt.json', 'wide_transfer/interventional_motion_external_headroom.py')


def regimes(family):
    return LAWS if FAMILIES[family].qualified else OUTSIDE


class Episodes(protected.Episodes):
    def __init__(self, family, law, switch, seed):
        with patch.multiple(protected, TASKS=TASKS, FAMILIES=FAMILIES):
            super().__init__(family, law, switch, seed)


class Witness:
    """Known-law witness that reads only the public feedback given to the learner."""

    fallback, guards, table = FALLBACK, {}, {}

    def __init__(self, family, law=None, diagnostic=()):
        self.family, self.law, self.diagnostic = family, law, diagnostic
        self.representation = self

    def start(self, observation):
        return self.advance((-1, 0, ((), ())), KEEP, observation)

    def advance(self, before, _action, observation):
        age, _, held = before
        age += 1
        if self.family == MEMORY_FAMILY and self.law is not None and not self.diagnostic:
            if age%tasks.PERIOD == 0:
                held = ((), ())
            for channel, kind in enumerate((tasks.REPORT_A, tasks.REPORT_B)):
                bit = observation-kind
                if bit in (0, 1):
                    verified = bit ^ int(self.law == 'observation')
                    held = (*held[:channel], (*held[channel], verified), *held[channel+1:])
        return age, observation, held

    def action(self, context, _remaining, abort=False):
        if abort:
            return FALLBACK
        age, observation, held = context
        if self.diagnostic:
            return REVERSE if age in self.diagnostic else KEEP
        if self.law is None:
            return KEEP
        if self.family == STENCIL:
            action = tasks.stencil_command(observation, self.law)
        elif self.family == NUMERICAL_FAMILY:
            action = tasks.drift_command(observation, self.law)
        elif observation in (tasks.SOURCE_A, tasks.SOURCE_B):
            action = tasks.PROBES[observation == tasks.SOURCE_B]
        elif observation in (tasks.REQUEST_A, tasks.REQUEST_B):
            readings = held[observation == tasks.REQUEST_B]
            voted = int(2*sum(readings) > len(readings))
            action = DRIVE[voted ^ int(self.law == 'objective')]
        else:
            action = KEEP
        return DRIVE[1-DRIVE.index(action)] if self.law == 'actions' and action in DRIVE else action


def reference(world):
    return Witness(world.family)


def witness(world, law):
    return Witness(world.family, law)


def floor(family, _law):
    return FAMILIES[family].baseline if FAMILIES[family].qualified else None


def ceiling(family, _law):
    return TASKS[family].ceiling


PANEL = portfolio.Evaluation(NAMESPACE, FAMILIES, regimes, Episodes, reference, witness,
                             floor, raw_return, ceiling, nominations=NOMINATIONS)


def manifest():
    receipt = read_json(RECEIPT)
    signature = verify()
    if (receipt['learner'] != signature or receipt['replays'] != 27 or receipt['run'] != 49096885227
            or receipt['artifact'] != 16669206586
            or receipt['sha256'] != '2dd89165df9eb73654ec29f1add0defb3e8d3f1db621115d5afa9f0c01e0ed05'):
        raise ValueError('external families must follow the independently verified hosted learner seal')
    return dict(learner=signature, sources={name: file_hash(ROOT/name) for name in SOURCES})


def lock():
    if read_json(LOCK) != manifest():
        raise ValueError('the registered observed-effect families or their measured headroom changed')
    return file_hash(LOCK)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--headroom', required=True, type=Path)
    output = parser.parse_args().headroom
    output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(output, headroom.evidence(sys.modules[__name__]))
