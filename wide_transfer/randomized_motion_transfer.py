"""Evaluate sealed randomized motion service on subsequently selected families."""

from functools import partial
from importlib import import_module
from types import SimpleNamespace
from unittest.mock import patch

from wide_transfer import public_cue_transfer_evaluation as scores
from wide_transfer import randomized_motion_live_study as live
from wide_transfer.panel import REGIMES


ARMS = live.ARMS
REFERENCE, PRIMARY = live.REFERENCE, live.PRIMARY
SHARDS, DRAWS, ENGINEERING = 6, tuple(range(2210000, 2210512)), 2209999
NAMESPACE = 'external-randomized-motion-transfer'
harness = live.harness


def compare(design, identity, *, namespace=NAMESPACE):
    with patch.multiple(live, panel=lambda _: design, NAMESPACE=namespace):
        return live.case(identity)


def cell(design, rows, arm):
    with patch.object(live, 'panel', lambda _: design):
        result = live.cell(rows, arm)
    if result['family'] == design.REFUSAL:
        return result
    difference = [int(row['arms'][REFERENCE]['scores']['final']['active'])
                  - int(row['arms'][arm]['scores']['final']['active']) for row in rows]
    return dict(result, activity_reduction_vs_clock=scores.bounded_lower(difference))


def verdict(design, cells):
    expected = {(family, law, arm) for family in design.FAMILIES
                for law in design.regimes(family) for arm in ARMS}
    if len(cells) != len(expected) or {(row['family'], row['law'], row['arm']) for row in cells} != expected:
        raise ValueError('need all registered family, law and arm outcomes')
    target = [row for row in cells if row['arm'] == PRIMARY and row['family'] != design.REFUSAL]
    controls = [row for row in cells if row['family'] == design.REFUSAL]
    ordinary = [row for row in target if row['law'] in REGIMES]
    adverse = [row for row in target if row['law'] not in REGIMES]
    nominated = [row for row in ordinary if design.NOMINATIONS[row['family']] == row['law']]
    if (len(ordinary), len(adverse), len(nominated)) != (20, 8, 4):
        raise ValueError('require four new families with all ordinary and adverse laws')
    gates = dict(
        late_joint_80=all(row['sampled_joint_80'] and row['final_joint_80'] for row in ordinary),
        early_joint_80=all(row['early_joint_80'] for row in nominated),
        early_lift=any(row['early_lift'] >= .10 for row in nominated),
        cumulative_recovery=sum(row['cumulative_lift'] >= .05 for row in nominated) >= 2,
        witness_lift=any(row['sequence_preservation'] >= .05
                         and (row['initial_witness_draws'] or row['repair_witness_draws'])
                         and (row['clock_motion_initial'] or row['clock_motion_repairs']) for row in nominated),
        cumulative_preservation=all(row['cumulative_lift'] >= -.05 for row in ordinary),
        late_preservation=all(row['final_lift'] >= -.05 for row in ordinary),
        harm=all(row['unconditional_upper'] <= .05
                 and (row['conditional_upper'] is None or row['conditional_upper'] <= .05) for row in target),
        adverse_decline=all(row['adverse_active_upper'] <= .05 for row in adverse),
        adversarial_detection=any(row['activity_reduction_vs_clock'] >= .10 and row['adverse_active_upper'] <= .05
                                  for row in adverse),
        stationary_alarm=all(row['alarm_upper'] <= .05 for row in ordinary if row['law'] == 'stationary'),
        scope=all(row['scope_failures'] == row['paid_losses'] == 0 for row in target),
        refusal=all(row['refused'] == row['draws'] and row['refusal_upper'] <= .05 for row in controls),
    )
    return dict(gates=gates, passed=all(gates.values()),
                late_joint_80=sum(row['sampled_joint_80'] and row['final_joint_80'] for row in ordinary),
                late_joint_90=sum(row['sampled_joint_90'] and row['final_joint_90'] for row in ordinary),
                early_joint_80=sum(row['early_joint_80'] for row in nominated),
                early_joint_90=sum(row['early_joint_90'] for row in nominated),
                families_with_motion=sorted({row['family'] for row in ordinary
                                            if row['clock_motion_initial'] or row['clock_motion_repairs']}))


def evaluate_case(design_name, identity):
    return compare(import_module(design_name), identity)


def registration(design):
    trial = SimpleNamespace(FAMILIES={family: SimpleNamespace(MEMORY_FAMILY=family) for family in design.FAMILIES},
                            ARMS=ARMS, matrix=design.matrix, case=partial(evaluate_case, design.__name__))
    return patch.multiple(harness, SHARDS=SHARDS, trial=trial, seal=design.lock, roster=design.roster,
                          cell=partial(cell, design), verdict=partial(verdict, design))
