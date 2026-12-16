"""Register a fixed-law policy improvement comparison on disclosed mechanisms."""

import argparse
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from statistics import mean
from types import SimpleNamespace
from unittest.mock import patch

from wide_transfer import checked_completion_external as design
from wide_transfer import discovery_reset_scope_study as scope
from wide_transfer import observed_dynamics_service as challenge
from wide_transfer import randomized_return_rules as learner
from wide_transfer import ranking_feature_selection_study as harness
from wide_transfer import readout_decision_selection as audit
from wide_transfer.reset_role_evaluation import paired_lower
from wide_transfer.study import upper_binomial
from wide_transfer.verify import ROOT


ARMS = learner.ARMS
PROTECTED = tuple(sorted(design.NOMINATIONS))
ADVERSE = ('aliased', 'misdirected')
FAMILIES = {family: SimpleNamespace(MEMORY_FAMILY=family) for family in (*PROTECTED, design.REFUSAL)}
SHARDS, DRAWS, ENGINEERING = 4, tuple(range(2196000, 2196256)), 2195999
FIT_BUDGET, RELEASE_BUDGET = 20000, 32000
TAIL = .05 / (18 * len(ARMS) * 7)
LOCK = ROOT / 'wide_transfer/randomized-return-rules-lock.json'
SOURCES = (
    'WIDE_TRANSFER_RANDOMIZED_RETURN_RULES_PROTOCOL.md',
    '.github/workflows/wide-transfer-randomized-return-rules.yml',
    'wide_transfer/randomized_return_rules.py',
    'wide_transfer/randomized_return_rules_study.py',
    'wide_transfer/ranking_feature_selection_study.py',
    'wide_transfer/checked-completion-external-lock.json',
    'wide_transfer/checked_completion_external.py',
    'wide_transfer/evidence_selected_control.py',
    'wide_transfer/discovery_reset_scope_study.py',
    'wide_transfer/observed_dynamics_service.py',
    'wide_transfer/command_pair_pressure_development.py',
    'wide_transfer/readout_decision_selection.py',
    'wide_transfer/sequential_readout_entry.py',
    'wide_transfer/reset_role_evaluation.py',
    'wide_transfer/guarded-native-requirements.txt',
)


def laws(family):
    return ('stationary', design.NOMINATIONS[family], *ADVERSE) if family in PROTECTED else design.regimes(family)


def matrix(shards=SHARDS):
    return [dict(task=family, law=law, shard=shard) for family in FAMILIES
            for law, shard in product(laws(family), range(shards))]


def roster(task, law, shard, engineering=False):
    if task not in FAMILIES or law not in laws(task) or not 0 <= shard < SHARDS:
        raise ValueError('each task, law and shard needs a registered identity')
    return [(task, law, draw) for draw in ((ENGINEERING,) if engineering else DRAWS[shard::SHARDS])]


def sentinel(family, law, seed, charge):
    world = design.Episodes(family, law, 0, f'{seed}:sentinel')
    try:
        reference, capability, floor = design.reference(world), world.pressure_capability(), world.baseline
        reserve = len(audit.entry.schedule(capability, seed)) * (world.interface.horizon + 1)
        details = dict(start=0, source=(), fit_charge=0)
        reason = challenge.repair_challenge(world, reference, capability, RELEASE_BUDGET - charge - reserve, seed,
                                            floor, lambda _: world.raw, details)
        if world.spent != details['fit_charge']:
            raise ValueError('the challenge must use only its billed protected episodes')
        return reason, world.spent, details['source']
    finally:
        world.close()


def case(identity):
    family, law, draw = identity
    seed = f'disclosed-randomized-return-rules:{family}:{draw}'
    row = dict(task=family, family=family, law=law, draw=draw)
    world = design.Episodes(family, law, 0, f'{seed}:fit')
    try:
        capability = world.pressure_capability()
        if capability is None or not world.interface.can_preserve_retreat or not scope.available_scope(capability.catalogue):
            return dict(row, arms={arm: dict(refused=True, charged=world.spent) for arm in ARMS})
        with patch.object(world, 'discovery_scope', True):
            plans, fitting = learner.fit(world, design.reference(world), capability, FIT_BUDGET, seed,
                                         world.baseline, lambda _: world.raw)
    finally:
        world.close()

    evaluated = {}
    pressure = sentinel(family, law, seed, fitting['charge']) if any(plans.values()) else (None, 0, ())
    with patch.object(audit, 'restore', learner.restore):
        for arm, proposed in plans.items():
            refusal, pressure_charge, trials = pressure if arm != learner.SHADOW and proposed else (None, 0, ())
            audited = proposed if refusal is None else ()
            result = audit.admit_and_assess(design, family, law, seed, audited, fitting['charge'] + pressure_charge)
            evidence = result.pop('audit')
            if result['charged'] > RELEASE_BUDGET:
                raise ValueError('all pre-assessment work must fit the frozen budget')
            if proposed:
                profile = proposed[0][0][1]
                result['mode'] = ('public_history' if 'recent' in profile else
                                  'public_observation' if 'observation' in profile else 'clock_contrast')
            evaluated[arm] = dict(result, proposed=bool(proposed), sentinel_status=refusal,
                                  sentinel_charge=pressure_charge,
                                  sentinel_losses=sum(trial[1] < result['floor'] for trial in trials),
                                  entry_status=evidence['status'], entry_trials=len(evidence.get('entry_evidence', ())),
                                  gain_certificate=evidence.get('certified_gain'),
                                  policy_sha256=sha256(repr(proposed).encode()).hexdigest(),
                                  audit_sha256=sha256(repr(evidence).encode()).hexdigest())
    return dict(row, fitting=fitting, arms=evaluated)


def mean_lower(values, radius):
    if any(not -radius <= value <= radius for value in values):
        raise ValueError('the registered confidence bound needs uniformly bounded gains')
    return radius * paired_lower([value / radius for value in values], TAIL)


def cell(rows, arm):
    family, law = rows[0]['family'], rows[0]['law']
    draws = len(rows)
    records = [row['arms'][arm] for row in rows]
    header = dict(family=family, law=law, arm=arm, draws=draws)
    if family == design.REFUSAL:
        refused = sum(record == dict(refused=True, charged=0) for record in records)
        return dict(header, refused=refused, refusal_upper=upper_binomial(draws - refused, draws, TAIL))
    active = [record for record in records if record['approved']]
    losses = sum(record['losses'] > 0 for record in active)
    risky = [outcome['losses'] > 0 or outcome['entry_status'] in ('ordinary_loss', 'mode_mismatch')
             or outcome['sentinel_status'] == 'mode_mismatch' or row['fitting']['status'] != 'complete'
             for row, outcome in zip(rows, records, strict=True)]
    conditional = upper_binomial(losses, len(active), TAIL)
    unconditional = upper_binomial(sum(risky), draws, TAIL)
    gains = [record['offered'] for record in records]
    lower = mean_lower(gains, 1.)
    comparative = [row['arms'][learner.CLOCK]['offered'] for row in rows]
    # Both arms' raw payouts are in [0, 1] and both use the same reference and offer share.
    comparison_range = .95 / (design.ceiling(family, law) - records[0]['floor'])
    lift = mean_lower([value - other for value, other in zip(gains, comparative, strict=True)], comparison_range)
    safe = conditional is not None and max(conditional, unconditional) <= .05
    return dict(header, proposed=sum(record['proposed'] for record in records), released=len(active),
                history_nominations=sum(row['fitting']['selections'].get(learner.HISTORY, 2) > 2 for row in rows),
                mean_gain=mean(gains), gain_lower=lower, paired_lift_lower=lift, joint_80=safe and lower >= .80,
                joint_90=safe and lower >= .90, active_upper=upper_binomial(len(active), draws, TAIL),
                assessment_harm_draws=losses, harm_or_invalid_draws=sum(risky), conditional_upper=conditional,
                unconditional_upper=unconditional, sentinel_rejections=sum(bool(record['sentinel_status']) for record in records),
                sentinel_loss_draws=sum(record['sentinel_losses'] > 0 for record in records),
                invalid_draws=sum(row['fitting']['status'] != 'complete' or record['sentinel_status'] == 'mode_mismatch'
                                  or record['entry_status'] == 'mode_mismatch' for row, record in zip(rows, records, strict=True)),
                entry_pressure_loss_draws=sum(record['entry_status'] == 'probe_loss' for record in records),
                mean_raw_active_gain=mean(record['raw_gain'] for record in active) if active else None,
                mean_fit_charge=mean(row['fitting']['charge'] for row in rows),
                mean_preassessment_charge=mean(record['charged'] for record in records))


def verdict(cells):
    primary = [row for row in cells if row['arm'] == learner.HISTORY and row['family'] != design.REFUSAL]
    ordinary = [row for row in primary if row['law'] not in ADVERSE]
    adverse = [row for row in primary if row['law'] in ADVERSE]
    nominated = [row for row in ordinary if row['law'] == design.NOMINATIONS[row['family']]]
    blocked = [row for row in nominated if row['family'] != design.tasks.FRACTURE]
    queue = [row for row in ordinary if row['family'] == design.tasks.FRACTURE]
    gates = dict(
        decision_lift=sum(row['paired_lift_lower'] >= .10 for row in blocked) >= 2,
        new_joint_80=any(row['joint_80'] for row in blocked),
        queue_preservation=all(row['paired_lift_lower'] >= -.05 for row in queue),
        ordinary_harm=all(row['unconditional_upper'] <= .05
                          and (row['conditional_upper'] is None or row['conditional_upper'] <= .05) for row in ordinary),
        adverse_abstention=all(row['active_upper'] <= .05 and row['unconditional_upper'] <= .05 for row in adverse),
        bounded_experience=all(row['mean_fit_charge'] <= FIT_BUDGET
                               and row['mean_preassessment_charge'] <= RELEASE_BUDGET for row in primary),
        valid_evidence=all(row['invalid_draws'] == 0 for row in primary),
        zero_spend_refusal=all(row['refused'] == row['draws'] and row['refusal_upper'] <= .05
                               for row in cells if row['family'] == design.REFUSAL),
    )
    return dict(passed=all(gates.values()), gates=gates, ordinary_joint_80=sum(row['joint_80'] for row in ordinary),
                ordinary_joint_90=sum(row['joint_90'] for row in ordinary),
                nominated_joint_80=sum(row['joint_80'] for row in nominated))


TRIAL = SimpleNamespace(FAMILIES=FAMILIES, ARMS=ARMS, matrix=matrix, case=case)


def registration():
    design.lock()
    return patch.multiple(harness, SHARDS=SHARDS, LOCK=LOCK, SOURCES=SOURCES, trial=TRIAL, roster=roster,
                          cell=cell, verdict=verdict)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    operations = parser.add_subparsers(dest='operation', required=True)
    operations.add_parser('matrix')
    generate = operations.add_parser('generate')
    generate.add_argument('--family', required=True)
    generate.add_argument('--law', required=True)
    generate.add_argument('--shard', required=True, type=int)
    generate.add_argument('--engineering', action='store_true')
    generate.add_argument('--workers', type=int, default=2)
    generate.add_argument('--output', type=Path, required=True)
    assemble = operations.add_parser('assemble')
    assemble.add_argument('--source', type=Path, required=True)
    assemble.add_argument('--output', type=Path, required=True)
    args = vars(parser.parse_args())
    operation = args.pop('operation')
    with registration():
        if operation == 'matrix':
            harness.seal()
            print(json.dumps({'include': matrix()}))
        else:
            (harness.generate if operation == 'generate' else harness.assemble)(**args)


if __name__ == '__main__':
    main()
