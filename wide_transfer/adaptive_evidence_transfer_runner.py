"""Score the frozen adaptive continuations on later-selected environment families."""

from functools import partial
from importlib import import_module
from types import SimpleNamespace
from unittest.mock import patch

from wide_transfer import adaptive_terminal_evidence_study as disclosed
from wide_transfer.panel import REGIMES


SHORT, MORE, DIRECT = ARMS = disclosed.ARMS
DISTRIBUTED, CONCENTRATED = 'distributed_feedback', 'concentrated_feedback'
PREDICTED = {DISTRIBUTED: MORE, CONCENTRATED: DIRECT}
NAMESPACE = 'held-out-adaptive-counterfactual-evidence'
SHARDS, ENGINEERING = 8, 2281999
DRAWS = tuple(range(2282000, 2283024))
PHASES, LIFT, HARM, TAIL = disclosed.PHASES, disclosed.LIFT, disclosed.HARM, disclosed.TAIL
harness, metric = disclosed.harness, disclosed.metric


def compare(design, identity):
    return disclosed.development.compare(design, identity, NAMESPACE)


def evaluate_case(name, identity):
    return compare(import_module(name), identity)


def cell(design, rows, arm):
    with patch.object(disclosed, 'REFUSAL', design.REFUSAL):
        result = disclosed.cell(rows, arm)
    if result['family'] != design.REFUSAL:
        with patch.object(metric, 'GAIN_TAIL', TAIL):
            result.update({f'{phase}_lift_vs_extension': metric.lift(rows, arm, MORE, phase) for phase in PHASES})
    return result


def verdict(design, cells):
    expected = {(name, law, arm) for name in design.FAMILIES for law in design.regimes(name) for arm in ARMS}
    if len(cells) != len(expected) or {(row['family'], row['law'], row['arm']) for row in cells} != expected:
        raise ValueError('require one complete record per registered family, law and arm')
    protected = [row for row in cells if row['family'] != design.REFUSAL]
    primary = [row for row in protected if row['arm'] == PREDICTED[design.MECHANISMS[row['family']]]]
    ordinary = [row for row in primary if row['law'] in REGIMES]
    adverse = [row for row in primary if row['law'] not in REGIMES]
    nominees = [row for row in ordinary if row['law'] == design.NOMINATIONS[row['family']]]
    if (len(ordinary), len(adverse), len(nominees)) != (20, 8, 4):
        raise ValueError('require four protected families and complete law rosters')
    supported = {kind: [] for kind in PREDICTED}
    for row in nominees:
        against = 'direct' if row['arm'] == MORE else 'extension'
        if (min(row[f'{phase}_lift'] for phase in PHASES) >= LIFT and row[f'final_lift_vs_{against}'] >= LIFT
                and row['extensions_approved'] >= .10 * row['draws']):
            supported[design.MECHANISMS[row['family']]].append(row['family'])
    late = {level: sum(row[f'sampled_joint_{level}'] and row[f'final_joint_{level}'] for row in ordinary)
            for level in (80, 90)}
    early = {level: sum(row[f'early_joint_{level}'] for row in nominees) for level in (80, 90)}
    unresolved = [dict(family=row['family'], law=row['law'], arm=row['arm'], exposed=row['exposed'])
                  for row in protected if row['exposed'] and metric.live.upper_binomial(0, row['exposed'], TAIL) > HARM]
    gates = dict(
        distributed_transfer=bool(supported[DISTRIBUTED]), concentrated_transfer=bool(supported[CONCENTRATED]),
        early_joint_80=early[80] == len(nominees), late_joint_80=late[80] == len(ordinary),
        preservation=all(min(row[f'{phase}_lift'] for phase in PHASES) >= -LIFT for row in ordinary),
        harm=all(row['unconditional_upper'] <= HARM and
                 (row['conditional_upper'] is None or row['conditional_upper'] <= HARM) for row in protected),
        exposure_precision=not unresolved,
        adverse_withdrawal=all(row['adverse_active_upper'] <= HARM for row in adverse),
        stationary_alarm=all(row['alarm_upper'] <= HARM for row in ordinary if row['law'] == 'stationary'),
        scope=all(row['paid_losses'] == row['scope_failures'] == 0 for row in protected),
        refusal=all(row['refused'] == row['draws'] and row['refusal_upper'] <= HARM
                    for row in cells if row['family'] == design.REFUSAL))
    return dict(gates=gates, passed=all(gates.values()), supported=supported, low_exposure=unresolved,
                late_joint_80=late[80], late_joint_90=late[90], early_joint_80=early[80], early_joint_90=early[90])


def registration(design):
    trial = SimpleNamespace(FAMILIES={name: SimpleNamespace(MEMORY_FAMILY=name) for name in design.FAMILIES},
                            ARMS=ARMS, matrix=design.matrix, case=partial(evaluate_case, design.__name__))
    return patch.multiple(harness, SHARDS=SHARDS, trial=trial, seal=design.lock, roster=design.roster,
                          cell=partial(cell, design), verdict=partial(verdict, design))
