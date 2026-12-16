"""Repeat the registered learner on the two families with a corrected payoff scale."""

from functools import partial
from importlib import import_module
from types import SimpleNamespace
from unittest.mock import patch

from wide_transfer import variable_commitment_transfer_runner as registered
from wide_transfer.envelope_panel import REGIMES


REFERENCE, FRESH, PRIMARY = ARMS = registered.ARMS
SHARDS, DRAWS, ENGINEERING = 8, tuple(range(2263000, 2263512)), 2262999
NAMESPACE = 'variable-commitment-corrected-payoff-replication'
harness, comparator, cell = registered.harness, registered.comparator, registered.cell


def evaluate_case(design_name, identity):
    return registered.compare(import_module(design_name), identity, NAMESPACE)


def verdict(design, cells):
    expected = {(family, law, arm) for family in design.FAMILIES for law in design.regimes(family) for arm in ARMS}
    if len(cells) != len(expected) or {(row['family'], row['law'], row['arm']) for row in cells} != expected:
        raise ValueError('account for every registered payout-correction condition and arm')
    protected = [row for row in cells if row['arm'] == PRIMARY and row['family'] != design.REFUSAL]
    ordinary = [row for row in protected if row['law'] in REGIMES]
    adverse = [row for row in protected if row['law'] not in REGIMES]
    nominated = [row for row in ordinary if design.NOMINATIONS[row['family']] == row['law']]
    if (len(ordinary), len(adverse), len(nominated)) != (10, 4, 2):
        raise ValueError('preserve both affected task families and all registered challenge laws')

    transferred = [row['family'] for row in nominated if row['variable_final_active'] >= .25 * row['draws']
                   and min(row['sampled_lift'], row['final_lift'], row['cumulative_lift']) >= .05]
    faster = [row['family'] for row in nominated if row['variable_rebind_draws'] >= .25 * row['draws']
              and row['early_lift_vs_full_fit'] >= .05
              and min(row['sampled_lift_vs_full_fit'], row['final_lift_vs_full_fit']) >= -.05]
    gates = dict(early_joint_80=all(row['early_joint_80'] for row in nominated),
                 late_joint_80=all(row['sampled_joint_80'] and row['final_joint_80'] for row in ordinary),
                 variable_count_transfer=len(transferred) == 2,
                 archive_repair=bool(faster),
                 preservation=all(min(row['sampled_lift'], row['final_lift'], row['cumulative_lift']) >= -.05
                                  for row in ordinary),
                 harm=all(row['unconditional_upper'] <= .05 and (row['conditional_upper'] is None
                          or row['conditional_upper'] <= .05) for row in protected),
                 adverse_withdrawal=all(row['adverse_active_upper'] <= .05 for row in adverse),
                 stationary_alarm=all(row['alarm_upper'] <= .05 for row in ordinary if row['law'] == 'stationary'),
                 scope=all(row['paid_losses'] == row['scope_failures'] == 0 for row in protected),
                 refusal=all(row['refused'] == row['draws'] and row['refusal_upper'] <= .05
                             for row in cells if row['family'] == design.REFUSAL))
    return dict(gates=gates, passed=all(gates.values()), transferred=sorted(transferred), faster=sorted(faster),
                early_joint_80=sum(row['early_joint_80'] for row in nominated),
                early_joint_90=sum(row['early_joint_90'] for row in nominated),
                late_joint_80=sum(row['sampled_joint_80'] and row['final_joint_80'] for row in ordinary),
                late_joint_90=sum(row['sampled_joint_90'] and row['final_joint_90'] for row in ordinary))


def registration(design):
    trial = SimpleNamespace(FAMILIES={name: SimpleNamespace(MEMORY_FAMILY=name) for name in design.FAMILIES},
                            ARMS=ARMS, matrix=design.matrix, case=partial(evaluate_case, design.__name__))
    return patch.multiple(harness, SHARDS=SHARDS, trial=trial, seal=design.lock, roster=design.roster,
                          cell=partial(cell, design), verdict=partial(verdict, design))


if __name__ == '__main__':
    with patch.multiple(comparator, registration=registration, __doc__=__doc__):
        comparator.main()
