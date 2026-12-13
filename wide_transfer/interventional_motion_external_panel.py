"""Register external motion transfer after the authenticated learner seal."""

import argparse
import sys
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import file_hash, read_json, write_csv
from wide_transfer import combined_external_panel as protected
from wide_transfer import interventional_motion_external_headroom as headroom
from wide_transfer import interventional_motion_external_study as study
from wide_transfer import interventional_motion_external_tasks as tasks
from wide_transfer import interventional_motion_transfer as learner
from wide_transfer.envelope_panel import Family, OUTSIDE
from wide_transfer.lease_retention_tasks import DRIVE
from wide_transfer.panel import FALLBACK
from wide_transfer.scope_monitor_evaluation import LAWS
from wide_transfer.scope_monitor_tasks import FAST, KEEP, REVERSE
from wide_transfer.triggered_audit_panel import raw_return
from wide_transfer.verify import ROOT
from wide_transfer.verify_interventional_motion_transfer import verify


TRACK, WELD, CONTRACTS, REFUSAL = ('disposable_crossings', 'continuous_backlash_weld',
                                   'censored_urn_contracts', 'urn_contracts_unprotected')
TASKS = {TRACK: tasks.DisposableCrossings, WELD: tasks.BacklashWeld,
         CONTRACTS: tasks.CensoredUrnContracts, REFUSAL: tasks.CensoredUrnContracts}
FAMILIES = {name: Family(task.horizon, task.baseline, name != REFUSAL) for name, task in TASKS.items()}
SHARDS = {name: study.QUALIFICATION_SHARDS if spec.qualified else study.REFUSAL_SHARDS for name, spec in FAMILIES.items()}
NOMINATIONS = {TRACK: 'actions', WELD: 'dynamics', CONTRACTS: 'objective'}
MEMORY_FAMILY = CONTRACTS
DRAWS, ENGINEERING, NAMESPACE = study.DRAWS, study.ENGINEERING, study.NAMESPACE
LOCK = ROOT/'wide_transfer/interventional-motion-external-lock.json'
RECEIPT = ROOT/'wide_transfer/interventional-motion-external-seal-receipt.json'
SOURCES = ('WIDE_TRANSFER_INTERVENTIONAL_MOTION_EXTERNAL.md', '.github/workflows/wide-transfer-interventional-motion-external.yml',
           'wide_transfer/interventional-motion-external-headroom.csv', 'wide_transfer/interventional-motion-external-seal-receipt.json',
           'wide_transfer/interventional_motion_external_headroom.py', 'wide_transfer/interventional_motion_external_panel.py',
           'wide_transfer/interventional_motion_external_study.py', 'wide_transfer/interventional_motion_external_tasks.py')


def regimes(family):
    return LAWS if FAMILIES[family].qualified else OUTSIDE


class Episodes(protected.Episodes):
    def __init__(self, family, law, switch, seed):
        with patch.multiple(protected, FAMILIES=FAMILIES, TASKS=TASKS):
            super().__init__(family, law, switch, seed)


class Witness:
    """Use task knowledge and the same causal public tokens available to the learner."""

    fallback, guards, table = FALLBACK, {}, {}

    def __init__(self, family, law=None, diagnostic=()):
        self.family, self.law, self.diagnostic = family, law, diagnostic
        self.representation = self

    def start(self, observation):
        return self.advance((-1, 0, (), ()), KEEP, observation)

    def advance(self, context, _action, observation):
        age, _, map_items, samples = context
        age += 1
        if self.law is not None and not self.diagnostic:
            if self.family == TRACK and observation:
                place, _, tiles = tasks.track_view(observation, self.law == 'observation')
                known = dict(map_items)
                known.update((place + step, reading) for step, reading in zip(tasks.ORIENTATIONS, tiles, strict=True))
                map_items = tuple(sorted(known.items()))
            elif self.family == CONTRACTS:
                if age % tasks.PERIOD == 0:
                    samples = ()
                if observation in (tasks.REPORT, tasks.REPORT+1):
                    samples = (*samples, (observation-tasks.REPORT) ^ int(self.law == 'observation'))
        return age, observation, map_items, samples

    def action(self, context, _remaining, abort=False):
        if abort:
            return FALLBACK
        age, token, map_items, samples = context
        if self.diagnostic:
            return REVERSE if age in self.diagnostic else KEEP
        if self.law is None or not token:
            return KEEP
        if self.family == TRACK:
            place, heading, _ = tasks.track_view(token, self.law == 'observation')
            target = tasks.BLUE if self.law == 'objective' else tasks.RED
            action = tasks.first_track_move(place, heading, dict(map_items), target)
        elif self.family == WELD:
            action = tasks.stabilize_for_weld(token, self.law)
        elif token == tasks.QUERY:
            action = FAST
        elif token == tasks.DECIDE and samples:
            action = DRIVE[int(2*sum(samples) > len(samples)) ^ int(self.law == 'objective')]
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


PANEL = learner.Evaluation(NAMESPACE, FAMILIES, regimes, Episodes, reference, witness, floor, raw_return,
                           ceiling, nominations=NOMINATIONS)


def manifest():
    receipt = read_json(RECEIPT)
    signature = verify()
    if (receipt['learner'] != signature or receipt['replays'] != 13 or receipt['run'] != 49088759856
            or receipt['artifact'] != 16665118028
            or receipt['sha256'] != '11005edd235d6250016719b8256047bcf453a9967985db3672fea2bd900bf6e3'):
        raise ValueError('external task selection requires the independently authenticated hosted learner seal')
    return dict(learner=signature, sources={name: file_hash(ROOT/name) for name in SOURCES})


def lock():
    if read_json(LOCK) != manifest():
        raise ValueError('the external task registration or its measured headroom changed')
    return file_hash(LOCK)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--headroom', required=True, type=Path)
    output = parser.parse_args().headroom
    output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(output, headroom.evidence(sys.modules[__name__]))
