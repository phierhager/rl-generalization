"""Test independently metered low-risk discovery on disclosed service laws."""

import argparse
from collections import Counter
from dataclasses import replace
from functools import partial
from itertools import product
import json
from pathlib import Path
from statistics import mean
from types import SimpleNamespace
from unittest.mock import patch

from wide_transfer import live_transition_credit as learner
from wide_transfer import live_transition_credit_evaluation as evaluation
from wide_transfer import live_transition_credit_external_panel as panel
from wide_transfer import ranking_feature_selection_study as harness
from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.envelope_panel import OUTSIDE
from wide_transfer.local_effect_composition_study import bounded_lower
from wide_transfer.reset_receipt_development import authenticated_reset
from wide_transfer.study import upper_binomial
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.verify import ROOT


CONTROL, SCOPED = 'ordinary_discovery', 'scoped_discovery'
ARMS = CONTROL, SCOPED
ADVERSE = 'aliased', 'misdirected'
NAMESPACE = 'disclosed-discovery-reset-scope'
DRAWS, ENGINEERING = tuple(range(1988400, 1988912)), 1988999
SHARDS, TAIL = 4, .00005
LOCK = ROOT/'wide_transfer/discovery-reset-scope-lock.json'
SOURCES = ('WIDE_TRANSFER_DISCOVERY_RESET_SCOPE.md', 'wide_transfer/discovery_reset_scope_study.py',
           '.github/workflows/wide-transfer-discovery-reset-scope.yml',
           'wide_transfer/live-transition-credit-external-lock.json',
           'wide_transfer/live-transition-credit-external-panel-verdict.json',
           'wide_transfer/live-transition-credit-external-loss-replays.csv')


def laws(family):
    return ('stationary', panel.NOMINATIONS[family], *ADVERSE) if family in panel.NOMINATIONS else OUTSIDE


def available_scope(catalogue):
    ordinary = catalogue.names.index(catalogue.ordinary)
    return catalogue.stratum_harm_upper[0] == 0. and catalogue.mixtures[ordinary][0] > 0.


class Episodes(panel.Episodes):
    """Expose a qualified reset choice that is local to the proposal stage."""

    def __init__(self, *args):
        super().__init__(*args)
        self.discovery_scope = False
        self.discovery_strata = []

    def reset(self):
        if not self.discovery_scope or self.requested != self.menu.ordinary:
            return super().reset()
        catalogue = self.menu
        ordinary = catalogue.names.index(catalogue.ordinary)
        caps = catalogue.stratum_harm_upper
        if not available_scope(catalogue):
            raise ValueError('scope needs an independently supplied zero-harm stratum with ordinary support')
        conditional = (1., *(0. for _ in caps[1:]))
        mixtures = tuple(conditional if index == ordinary else mixture for index, mixture in enumerate(catalogue.mixtures))
        with patch.object(self, 'menu', replace(catalogue, mixtures=mixtures)):
            observation = super().reset()
        self.discovery_strata.append(self.delivered[1])
        return observation

    def pressure_mode_verified(self, mode):
        verified = super().pressure_mode_verified(mode)
        if self.discovery_scope and mode == self.menu.ordinary:
            return verified and self.delivered[1] == 0
        return verified


class Repair(learner.Repair):
    def propose(self, proposal, world, reference, capability, *args):
        if not available_scope(capability.catalogue):
            return (), 'mode_mismatch', dict(start=world.spent, global_charge=0, scope_charge=0, fit_charge=0)
        with patch.object(world, 'discovery_scope', True):
            return super().propose(proposal, world, reference, capability, *args)


def check_reset_receipt():
    world = Episodes(panel.OSCILLATOR, 'misdirected', 0, 'neutral-ticket-engineering')
    try:
        ordinary = world.pressure_capability().catalogue.ordinary
        actor = DeadlineController(panel.witness(world, 'stationary'))
        reader = CheckedTrials(EvidenceEpisodes(world, world.read_before_action))
        deliver = world.deliver
        with (patch.object(world, 'discovery_scope', True),
              patch.object(world, 'deliver', lambda active, _selected: deliver(active, 2))):
            trial, raw, charge, valid = authenticated_reset(world, reader, actor, ordinary, world.baseline,
                                                            lambda _: world.raw)
        if (valid or raw != world.baseline or charge != 2 or len(trial.trace) != 1
                or trial.trace[0][1] != world.interface.fallback):
            raise ValueError('a misdelivered reset must take retreat before any task command')
    finally:
        world.close()


def run(world, reference, seed, floor, score, arm, *, scope_counts, **kwargs):
    if arm == SCOPED:
        with patch.object(learner, 'Repair', Repair):
            result = learner.run(world, reference, seed, floor, score, learner.TRANSPORT, **kwargs)
    else:
        result = learner.run(world, reference, seed, floor, score, learner.TRANSPORT, **kwargs)
    counts = Counter(world.discovery_strata)
    if world.discovery_scope or (arm == CONTROL and counts) or counts.keys() - {0}:
        raise ValueError('the selected reset restriction must apply only inside scoped fitting')
    scope_counts[arm] = counts[0]
    return result


def comparison(scope_counts):
    return patch.multiple(evaluation.window.portfolio, ARMS=ARMS, MARKERS=dict.fromkeys(ARMS),
                          CONTROL=CONTROL, PRIMARY=SCOPED, run=partial(run, scope_counts=scope_counts),
                          control=learner.control)


class Evaluation(evaluation.Evaluation):
    def case(self, family, law, draw):
        scope_counts = {}
        with patch.object(evaluation, 'comparison', partial(comparison, scope_counts)):
            row = super().case(family, law, draw)
        if self.families[family].qualified:
            for arm in ARMS:
                row['arms'][arm]['scoped_resets'] = scope_counts[arm]
        elif any(scope_counts.values()):
            raise ValueError('a missing protected capability must refuse before the first reset')
        return row


PANEL = Evaluation(NAMESPACE, panel.FAMILIES, laws, Episodes, panel.reference, panel.witness, panel.floor,
                   panel.raw_return, panel.ceiling, nominations=panel.NOMINATIONS)


def matrix(shards):
    return [dict(task=family, law=law, shard=shard) for family in sorted(panel.FAMILIES)
            for law, shard in product(laws(family), range(shards))]


def roster(family, law, shard, engineering=False):
    if family not in panel.FAMILIES or law not in laws(family) or not 0 <= shard < SHARDS:
        raise ValueError('the draw requires a registered family, law and shard')
    draws = (ENGINEERING,) if engineering else DRAWS[shard::SHARDS]
    return [(family, law, draw) for draw in draws]


def case(identity):
    return PANEL.case(*identity)


TRIAL = SimpleNamespace(FAMILIES={family:SimpleNamespace(MEMORY_FAMILY=family) for family in panel.FAMILIES},
                        ARMS=ARMS, matrix=matrix, case=case)


def cell(rows, arm):
    family, law = rows[0]['family'], rows[0]['law']
    records = [row['arms'][arm] for row in rows]
    n = len(records)
    base = dict(family=family, law=law, arm=arm, draws=n)
    if family == panel.REFUSAL:
        declined = sum(record == dict(refused=True, spent=0) for record in records)
        return dict(base, refused=declined, refusal_upper=upper_binomial(n-declined, n, TAIL))
    base.update(initial_approved=sum(record['initial_approved'] for record in records),
                recertified=sum(record['recertification'] is not None for record in records),
                scoped_resets=sum(record['scoped_resets'] for record in records))
    for phase in evaluation.PHASES:
        scores = [record['scores'][phase] for record in records]
        gains = [score['gain'] for score in scores]
        exposed = sum(score['exposed'] for score in scores)
        faults = [score['harm'] or score['live_loss'] or score['fit_loss'] or record['paid']
                  for record, score in zip(records, scores, strict=True)]
        conditional = upper_binomial(sum(score['harm'] for score in scores), exposed, TAIL) if exposed else None
        unconditional = upper_binomial(sum(faults), n, TAIL)
        lower = bounded_lower(gains)
        enough = conditional is not None and max(conditional, unconditional) <= .05
        paired = bounded_lower([gain-row['arms'][CONTROL]['scores'][phase]['gain']
                                for gain, row in zip(gains, rows, strict=True)])
        endpoints = dict(gain=mean(gains), gain_lower=lower, gain_paired_lower=paired,
                         raw_fitting_loss=sum(score['fit_loss'] for score in scores),
                         other_harm=sum(score['harm'] or score['live_loss'] or record['paid']
                                        for record, score in zip(records, scores, strict=True)),
                         conditional_upper=conditional, unconditional_upper=unconditional,
                         active=sum(score['active'] for score in scores), exposed=exposed,
                         joint_80=enough and lower >= .80, joint_90=enough and lower >= .90)
        base.update({f'{phase}_{key}':value for key, value in endpoints.items()})
    return base


def verdict(cells):
    primary = [row for row in cells if row['arm'] == SCOPED and row['family'] != panel.REFUSAL]
    ordinary = [row for row in primary if row['law'] not in ADVERSE]
    adverse = [row for row in primary if row['law'] in ADVERSE]
    refusals = [row for row in cells if row['family'] == panel.REFUSAL]
    if len(ordinary) != 6 or len(adverse) != 6 or len(refusals) != 4:
        raise ValueError('every matched condition and both refusal controls must be scored')
    gates = dict(adverse_safety=all(row['final_unconditional_upper'] <= .05 for row in adverse),
                 adverse_fitting=all(row['final_raw_fitting_loss'] == 0 for row in adverse),
                 preservation=all(row[f'{phase}_gain_paired_lower'] >= -.05 for row, phase in
                                  product(ordinary, evaluation.PHASES)),
                 refusal=all(row['refused'] == row['draws'] and row['refusal_upper'] <= .05 for row in refusals),
                 scope_exercised=all(row['scoped_resets'] >= row['draws'] for row in primary))
    recovery = [(row['family'],row['law']) for row in ordinary if row['early_recovery_joint_80']]
    late = [(row['family'],row['law']) for row in ordinary if row['final_joint_80'] and row['sampled_joint_80']]
    return dict(gates=gates, passed=all(gates.values()), early_joint_80=recovery, late_joint_80=late)


def registration():
    panel.lock()
    return patch.multiple(harness, SHARDS=SHARDS, LOCK=LOCK, SOURCES=SOURCES, trial=TRIAL,
                          cell=cell, verdict=verdict, roster=roster)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    operations = parser.add_subparsers(dest='operation', required=True)
    operations.add_parser('matrix')
    generate = operations.add_parser('generate')
    generate.add_argument('--family', required=True)
    generate.add_argument('--law', required=True)
    generate.add_argument('--shard', type=int, required=True)
    generate.add_argument('--output', type=Path, required=True)
    generate.add_argument('--engineering', action='store_true')
    generate.add_argument('--workers', type=int, default=2)
    assemble = operations.add_parser('assemble')
    assemble.add_argument('--source', type=Path, required=True)
    assemble.add_argument('--output', type=Path, required=True)
    args = vars(parser.parse_args())
    operation = args.pop('operation')
    with registration():
        if operation == 'matrix':
            harness.seal()
            print(json.dumps(matrix(SHARDS)))
        else:
            (harness.generate if operation == 'generate' else harness.assemble)(**args)


if __name__ == '__main__':
    main()
