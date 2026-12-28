"""Compare protected joint reply proposals on a frozen external roster."""

import argparse
from functools import partial
from importlib import import_module
from pathlib import Path
from statistics import mean
from types import SimpleNamespace
from unittest.mock import patch

from wide_transfer import evidence_priority_transfer_runner as inherited
from wide_transfer import public_cue_transfer_evaluation as statistic
from wide_transfer import reply_pattern_live_development as live
from wide_transfer import variable_history_transfer_portfolio as routes
from wide_transfer.envelope_panel import REGIMES


REFERENCE, SHORT, PRIMARY = ARMS = 'previous_reply_service', 'joint_pattern_32', 'joint_pattern_48'
BUDGETS = {SHORT: 32, PRIMARY: 48}
SHARDS, DRAWS, ENGINEERING = 8, tuple(range(2246000, 2246512)), 2245999
NAMESPACE = 'held-out-joint-response-patterns'
harness = inherited.harness


def compare(design, identity, namespace=NAMESPACE):
    shared, collected = None, {}
    for arm in ARMS:
        if arm == REFERENCE:
            result = live.run_case(design, identity, live.ARMS[0], namespace)
        else:
            with patch.object(live.patterns, 'FIT', BUDGETS[arm]):
                result = live.run_case(design, identity, live.ARMS[1], namespace)
        collected[arm], = result.pop('arms').values()
        if shared is not None and result != shared:
            raise ValueError('compare the three policies on the same environment and recovery clocks')
        shared = result
    return dict(shared, arms=collected)


def evaluate_case(design_name, identity):
    return compare(import_module(design_name), identity)


def cell(design, rows, arm):
    with patch.multiple(statistic, ARMS=ARMS, REFERENCE=REFERENCE, COLD=SHORT, WARM=PRIMARY, PRIMARY=PRIMARY):
        result = statistic.cell(design, rows, arm)
    if result['family'] == design.REFUSAL:
        return result
    histories = [row['arms'][arm] for row in rows]
    evidence = [row['joint_reply_patterns'] for row in histories]
    result.update(pattern_checked=sum(bool(item['checked_alphabets']) for item in evidence),
                  pattern_nominated=sum(bool(item['nominations']) for item in evidence),
                  archived_pattern_rechecked=sum(bool(item['rechecks']) for item in evidence),
                  mean_pattern_charge=mean(item['pattern_charge'] + item['archive_charge'] for item in evidence),
                  pattern_final_active=sum(routes.active_route(row, arm, 'final') == live.TAG for row in rows))
    for measure in ('early', 'sampled', 'final', 'cumulative'):
        result[f'{measure}_lift_vs_full_fit'] = statistic.lift(rows, arm, PRIMARY, measure)
    return result


def verdict(design, cells):
    expected = {(family, law, arm) for family in design.FAMILIES for law in design.regimes(family) for arm in ARMS}
    indexed = {(row['family'], row['law'], row['arm']): row for row in cells}
    if len(cells) != len(expected) or set(indexed) != expected:
        raise ValueError('evaluate every registered environment, law and arm exactly once')
    protected = [row for row in cells if row['arm'] == PRIMARY and row['family'] != design.REFUSAL]
    ordinary = [row for row in protected if row['law'] in REGIMES]
    adverse = [row for row in protected if row['law'] not in REGIMES]
    nominated = [row for row in ordinary if design.NOMINATIONS[row['family']] == row['law']]
    if (len(ordinary), len(adverse), len(nominated)) != (20, 8, 4):
        raise ValueError('require four first-assessment families with five ordinary and two adverse laws each')
    transferred = [row['family'] for row in nominated if row['pattern_final_active'] >= .25 * row['draws']
                   and min(row['sampled_lift'], row['final_lift'], row['cumulative_lift']) >= .05]
    shorter = [indexed[row['family'], row['law'], SHORT] for row in nominated]
    faster = [row['family'] for row in shorter if row['early_lift_vs_full_fit'] >= .05
              and min(row['sampled_lift_vs_full_fit'], row['final_lift_vs_full_fit']) >= -.05]
    gates = dict(early_joint_80=all(row['early_joint_80'] for row in nominated),
                 late_joint_80=all(row['sampled_joint_80'] and row['final_joint_80'] for row in ordinary),
                 pattern_transfer=len(transferred) >= 2,
                 shortened_fit=bool(faster),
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


def main():
    options = argparse.ArgumentParser(description=__doc__)
    options.add_argument('--design', required=True)
    operations = options.add_subparsers(dest='operation', required=True)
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
    values = vars(options.parse_args())
    design = import_module(values.pop('design'))
    operation = values.pop('operation')
    with registration(design):
        (harness.generate if operation == 'generate' else harness.assemble)(**values)


if __name__ == '__main__':
    main()
