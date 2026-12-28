"""Compare evidence-prioritized discovery and repair on a frozen external roster."""

from functools import partial
from importlib import import_module
from statistics import mean
from types import SimpleNamespace
from unittest.mock import patch

from wide_transfer import evidence_priority_transfer_portfolio as portfolio
from wide_transfer import public_cue_transfer_evaluation as statistic
from wide_transfer import public_history_reuse_external_runner as runner
from wide_transfer import variable_history_transfer_portfolio as previous
from wide_transfer.envelope_panel import REGIMES


REFERENCE, PROGRAM, REPLY, PRIMARY = portfolio.ARMS
ARMS = portfolio.ARMS
ARM_SETTINGS = dict(REFERENCE=REFERENCE, COLD=PROGRAM, WARM=REPLY, PRIMARY=PRIMARY, ARMS=ARMS)
ROUTES = dict(portfolio.programs.inherited.ROUTES, context_program=portfolio.programs.TAG)
SHARDS, DRAWS, ENGINEERING = 8, tuple(range(2244000, 2244512)), 2243999
harness = runner.harness


def evaluate_case(design_name, identity):
    return portfolio.compare(import_module(design_name), identity)


def cell(design, rows, arm):
    with patch.multiple(previous, ARMS=ARMS, ARM_SETTINGS=ARM_SETTINGS, ROUTES=ROUTES, EVENT=PROGRAM):
        result = previous.cell(design, rows, arm)
    if result['family'] == design.REFUSAL:
        return result
    histories = [row['arms'][arm] for row in rows]
    repairs = [outcome['adaptive_reply_refresh'] for outcome in histories]
    searches = [outcome['program_return_screen'] for outcome in histories]
    result.update(adaptive_repair_draws=sum(bool(row['first_survey_supported'] or row['extended_survey_supported'])
                                            for row in repairs),
                  extended_survey_draws=sum(bool(row['extended_survey_supported']) for row in repairs),
                  reused_binding_draws=sum(bool(outcome['return_map_evidence']['archive_nominations'])
                                           for outcome in histories),
                  program_search_draws=sum(bool(row['searches']) for row in searches),
                  program_nomination_draws=sum(bool(row['proposals']) for row in searches),
                  mean_program_charge=mean(row['program_charge'] for row in searches),
                  mean_reply_survey_resets=mean(row['survey_resets'] for row in repairs),
                  mean_reply_recheck_charge=mean(row['recheck_charge'] for row in repairs))
    for against, name in ((PROGRAM, 'program'), (REPLY, 'reply')):
        for measure in ('early', 'sampled', 'final', 'cumulative'):
            result[f'{measure}_lift_vs_{name}'] = statistic.lift(rows, arm, against, measure)
    return result


def verdict(design, cells):
    expected = {(family, law, arm) for family in design.FAMILIES for law in design.regimes(family) for arm in ARMS}
    index = {(row['family'], row['law'], row['arm']): row for row in cells}
    if len(cells) != len(expected) or set(index) != expected:
        raise ValueError('score every preregistered transfer condition and arm once')
    main = [row for row in cells if row['family'] != design.REFUSAL and row['arm'] == PRIMARY]
    ordinary = [row for row in main if row['law'] in REGIMES]
    adverse = [row for row in main if row['law'] not in REGIMES]
    nominated = [row for row in ordinary if row['law'] == design.NOMINATIONS[row['family']]]
    if (len(ordinary), len(adverse), len(nominated)) != (20, 8, 4):
        raise ValueError('require five ordinary and two adverse laws per prospective family')
    program_transfer, reply_transfer = [], []
    for row in nominated:
        family, law, n = row['family'], row['law'], row['draws']
        program, reply = index[family, law, PROGRAM], index[family, law, REPLY]
        if program['context_program_final_active'] >= .25*n and min(program['sampled_lift'], program['final_lift'],
                                                                  program['cumulative_lift']) >= .05:
            program_transfer.append(family)
        if (reply['adaptive_repair_draws'] >= .25*n and reply['exclusive_early_repaired'] >= .25*n
                and min(reply['early_lift'], reply['cumulative_lift']) >= .05):
            reply_transfer.append(family)
    gates = dict(
        early_joint_80=all(row['early_joint_80'] for row in nominated),
        late_joint_80=all(row['sampled_joint_80'] and row['final_joint_80'] for row in ordinary),
        distinct_transfer=any(program != reply for program in program_transfer for reply in reply_transfer),
        preservation=all(min(row['sampled_lift'], row['final_lift'], row['cumulative_lift'],
                             row['sampled_lift_vs_program'], row['final_lift_vs_program'], row['cumulative_lift_vs_program'],
                             row['sampled_lift_vs_reply'], row['final_lift_vs_reply'], row['cumulative_lift_vs_reply']) >= -.05
                         for row in ordinary),
        harm=all(row['unconditional_upper'] <= .05 and
                 (row['conditional_upper'] is None or row['conditional_upper'] <= .05) for row in main),
        adverse_decline=all(row['adverse_active_upper'] <= .05 for row in adverse),
        stationary_alarm=all(row['alarm_upper'] <= .05 for row in ordinary if row['law'] == 'stationary'),
        scope=all(row['paid_losses'] == row['scope_failures'] == 0 for row in main),
        refusal=all(row['refused'] == row['draws'] and row['refusal_upper'] <= .05
                    for row in cells if row['family'] == design.REFUSAL),
    )
    return dict(gates=gates, passed=all(gates.values()), program_families=sorted(program_transfer),
                repair_families=sorted(reply_transfer), early_joint_80=sum(row['early_joint_80'] for row in nominated),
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
