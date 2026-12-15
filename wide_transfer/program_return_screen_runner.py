"""Score complete-policy screening under the unchanged protected service clocks."""

from functools import partial
from importlib import import_module
from statistics import mean
from types import SimpleNamespace
from unittest.mock import patch

from wide_transfer import checked_program_return_screen as policy
from wide_transfer import public_cue_transfer_evaluation as statistic
from wide_transfer import public_history_reuse_external_runner as runner
from wide_transfer import variable_history_transfer_portfolio as previous
from wide_transfer.envelope_panel import REGIMES


BASE, RANK, MATCHED, PRIMARY = policy.ARMS
ARMS = policy.ARMS
SHARDS, DRAWS, ENGINEERING = 8, tuple(range(2242600, 2243112)), 2242599
ARM_SETTINGS = dict(REFERENCE=BASE, COLD=RANK, WARM=MATCHED, PRIMARY=PRIMARY, ARMS=ARMS)
ROUTES = dict(policy.inherited.ROUTES, context_program=policy.TAG)
harness = runner.harness


def evaluate_case(design_name, identity):
    return policy.compare(import_module(design_name), identity)


def cell(design, rows, arm):
    with patch.multiple(previous, ARMS=ARMS, ARM_SETTINGS=ARM_SETTINGS, ROUTES=ROUTES, EVENT=MATCHED):
        result = previous.cell(design, rows, arm)
    if result['family'] == design.REFUSAL:
        return result
    values = [row['arms'][arm]['program_return_screen'] for row in rows]
    result.update(program_search_draws=sum(bool(trace['searches']) for trace in values),
                  screen_draws=sum(bool(trace['completed_screens']) for trace in values),
                  screen_changed_draws=sum(bool(trace['changed_choices']) for trace in values),
                  program_recheck_draws=sum(bool(trace['rechecks']) for trace in values),
                  mean_program_charge=mean(trace['program_charge'] for trace in values),
                  program_budget_declines=sum(trace['budget_declines'] for trace in values))
    for against, name in ((RANK, 'rank'), (MATCHED, 'matched')):
        for phase in ('early', 'sampled', 'final', 'cumulative'):
            result[f'{phase}_lift_vs_{name}'] = statistic.lift(rows, arm, against, phase)
    return result


def verdict(design, cells):
    expected = {(family, law, arm) for family in design.FAMILIES for law in design.regimes(family) for arm in ARMS}
    if len(cells) != len(expected) or {(row['family'], row['law'], row['arm']) for row in cells} != expected:
        raise ValueError('require every registered screening cell once')
    protected = [row for row in cells if row['family'] != design.REFUSAL and row['arm'] == PRIMARY]
    ordinary = [row for row in protected if row['law'] in REGIMES]
    adverse = [row for row in protected if row['law'] not in REGIMES]
    nominated = [row for row in ordinary if row['law'] == design.NOMINATIONS.get(row['family'])]
    useful = [(row['family'], row['law']) for row in nominated
              if row['screen_draws'] >= .25*row['draws'] and row['screen_changed_draws'] >= .05*row['draws']
              and min(row['sampled_lift_vs_matched'], row['final_lift_vs_matched'],
                      row['cumulative_lift_vs_matched']) >= .05]
    rules = dict(
        screened_choice=bool(useful),
        opportunity_cost=any((row['family'], row['law']) in useful and
                             min(row['sampled_lift_vs_rank'], row['final_lift_vs_rank'],
                                 row['cumulative_lift_vs_rank']) >= 0 for row in nominated),
        late_joint_80=all(row['sampled_joint_80'] and row['final_joint_80'] for row in nominated),
        early_joint_80=all(row['early_joint_80'] for row in nominated),
        preservation=all(min(row['sampled_lift'], row['final_lift'], row['cumulative_lift']) >= -.05
                         for row in ordinary),
        harm=all(row['unconditional_upper'] <= .05 and
                 (row['conditional_upper'] is None or row['conditional_upper'] <= .05) for row in protected),
        adverse_decline=all(row['adverse_active_upper'] <= .05 for row in adverse),
        stationary_alarm=all(row['alarm_upper'] <= .05 for row in ordinary if row['law'] == 'stationary'),
        scope=all(row['paid_losses'] == row['scope_failures'] == 0 for row in protected),
        refusal=all(row['refused'] == row['draws'] and row['refusal_upper'] <= .05
                    for row in cells if row['family'] == design.REFUSAL),
    )
    return dict(gates=rules, passed=all(rules.values()), useful_screening=sorted(useful),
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
    with patch.object(runner, 'registration', registration):
        runner.main()
