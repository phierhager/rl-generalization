"""Register independent families after authenticating the composable learner seal."""

import argparse
import sys
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import file_hash, read_json, write_csv
from wide_transfer import combined_external_panel as protected
from wide_transfer import composable_effect_external_study as study
from wide_transfer import composable_effect_external_tasks as tasks
from wide_transfer import composable_effect_portfolio as portfolio
from wide_transfer import interventional_motion_external_headroom as headroom
from wide_transfer.envelope_panel import Family, OUTSIDE
from wide_transfer.lease_retention_tasks import DRIVE
from wide_transfer.panel import FALLBACK
from wide_transfer.scope_monitor_evaluation import LAWS
from wide_transfer.scope_monitor_tasks import KEEP, REVERSE
from wide_transfer.triggered_audit_panel import raw_return
from wide_transfer.verify import ROOT
from wide_transfer.verify_composable_effect_portfolio import verify


SPATIAL_FAMILY, NUMERICAL_FAMILY, MEMORY_FAMILY, REFUSAL = (
    'bounded_relay_alignment', 'coasting_coupler_handoff', 'multiplexed_source_ranking', 'ranking_unprotected')
TASKS = {SPATIAL_FAMILY: tasks.BoundedRelayAlignment, NUMERICAL_FAMILY: tasks.CoastingCouplerHandoff,
         MEMORY_FAMILY: tasks.MultiplexedSourceRanking, REFUSAL: tasks.MultiplexedSourceRanking}
FAMILIES = {family: Family(task.horizon, task.baseline, family != REFUSAL) for family, task in TASKS.items()}
SHARDS = {family: study.QUALIFICATION_SHARDS if spec.qualified else study.REFUSAL_SHARDS
          for family, spec in FAMILIES.items()}
NOMINATIONS = {SPATIAL_FAMILY: 'actions', NUMERICAL_FAMILY: 'dynamics', MEMORY_FAMILY: 'objective'}
NAMESPACE, DRAWS, ENGINEERING = study.NAMESPACE, study.DRAWS, study.ENGINEERING
RECEIPT = ROOT/'wide_transfer/composable-effect-external-seal-receipt.json'
LOCK = ROOT/'wide_transfer/composable-effect-external-lock.json'
SOURCES = ('WIDE_TRANSFER_COMPOSABLE_EFFECT_EXTERNAL.md', 'wide_transfer/composable_effect_external_panel.py',
           'wide_transfer/composable_effect_external_tasks.py', 'wide_transfer/composable-effect-external-headroom.csv',
           'wide_transfer/composable-effect-external-seal-receipt.json',
           'wide_transfer/interventional_motion_external_headroom.py')


def regimes(family):
    return LAWS if FAMILIES[family].qualified else OUTSIDE


class Episodes(protected.Episodes):
    def __init__(self, family, law, switch, seed):
        with patch.multiple(protected, TASKS=TASKS, FAMILIES=FAMILIES):
            super().__init__(family, law, switch, seed)


class Witness:
    """Use known mechanics and the same available readings as an online learner."""

    fallback, guards, table = FALLBACK, {}, {}

    def __init__(self, family, law=None, diagnostic=()):
        self.family, self.law, self.diagnostic = family, law, diagnostic
        self.representation = self

    def start(self, observation):
        return self.advance((-1, 0, ((), ())), KEEP, observation)

    def advance(self, old, _command, observation):
        age, _, held = old
        age += 1
        if self.family == MEMORY_FAMILY and self.law is not None and not self.diagnostic:
            tick = age % tasks.PERIOD
            if tick == 0:
                held = ((), ())
            painted = observation - tasks.PACKET
            if painted in range(3):
                source = int(tick >= 12)
                level = 2-painted if self.law == 'observation' else painted
                held = (*held[:source], (*held[source], level), *held[source+1:])
        return age, observation, held

    def action(self, current, _remaining, abort=False):
        if abort:
            return FALLBACK
        age, token, held = current
        if self.diagnostic:
            return REVERSE if age in self.diagnostic else KEEP
        if self.law is None:
            return KEEP
        if self.family == SPATIAL_FAMILY:
            action = tasks.relay_command(token, self.law)
        elif self.family == NUMERICAL_FAMILY:
            action = tasks.handoff_action(token, self.law)
        elif token in (tasks.SOURCE_A, tasks.SOURCE_B):
            source = int(token == tasks.SOURCE_B)
            action = tasks.PROBES[source] if len(held[source]) < 2 else KEEP
        elif token in (tasks.HIGH, tasks.LOW):
            def vote(values):
                counts = Counter(values)
                return max(values, key=lambda value:(counts[value], value==values[-1])) if values else 1

            left, right = map(vote, held)
            optimum = int(right > left) if token == tasks.HIGH else int(right < left)
            action = DRIVE[optimum ^ int(self.law == 'objective')]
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


PANEL = portfolio.Evaluation(NAMESPACE, FAMILIES, regimes, Episodes, reference, witness, floor, raw_return, ceiling,
                             nominations=NOMINATIONS)


def manifest():
    receipt = read_json(RECEIPT)
    signature = verify()
    expected = dict(learner=signature, run=49102408156, artifact=16671257875,
                    sha256='068c3ee9be44ec877034dab32a9da9d68d46f48c6633d022111920b9ad2bd926', replays=23)
    if receipt != expected:
        raise ValueError('external families must follow the independently authenticated hosted learner seal')
    return dict(learner=signature, sources={name:file_hash(ROOT/name) for name in SOURCES})


def lock():
    if read_json(LOCK) != manifest():
        raise ValueError('the externally registered families or their measured headroom changed')
    return file_hash(LOCK)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--headroom', type=Path, required=True)
    output = parser.parse_args().headroom
    output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(output, headroom.evidence(sys.modules[__name__]))
