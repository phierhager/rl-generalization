"""Evaluate frozen report-group programmes on independently selected live families."""

from functools import partial
from importlib import import_module
from statistics import mean
from types import SimpleNamespace
from unittest.mock import patch

from wide_transfer import live_report_group_development as study
from wide_transfer import observation_live_credit_runner as prior
from wide_transfer.panel import REGIMES


CONTROL, GROUPED, PRIMARY = ARMS = study.ARMS
NAMESPACE = 'held-out-live-report-group-certification'
SHARDS, ENGINEERING = 8, 2293997
DRAWS = tuple(range(2294000, 2295024))
TAIL, LIFT, HARM = prior.TAIL, prior.LIFT, prior.HARM
PHASES, metric, harness = prior.PHASES, prior.metric, prior.harness


def evaluate_case(name, identity):
    return study.compare(import_module(name), identity, NAMESPACE)


def cell(panel, rows, arm):
    with (patch.multiple(metric, ARMS=ARMS, REFERENCE=CONTROL, COLD=CONTROL, WARM=GROUPED, PRIMARY=PRIMARY, GAIN_TAIL=TAIL),
          patch.object(metric.live, 'TAIL', TAIL)):
        result = metric.cell(panel, rows, arm)
        if result['family'] == panel.REFUSAL:
            return result
        result.update({f'{phase}_lift_vs_grouped': metric.lift(rows, arm, GROUPED, phase) for phase in ('early', *PHASES)})
    nominations = approvals_early = approvals_final = 0
    for row in rows:
        trace = row['arms'][arm]
        starts = {event['start'] for event in trace['binding_events']
                  if event['mode'].startswith('group_') and event['accepted'] and event['start'] >= row['switch']}
        approved = [trial['finish'] for trial in trace['trials']
                    if trial['approval'] and trial['route'] == study.live.TAG and trial['start'] in starts]
        nominations += bool(starts)
        approvals_early += any(clock <= row['clocks']['early'] for clock in approved)
        approvals_final += any(clock <= row['clocks']['final'] for clock in approved)
    events = [event for row in rows for event in row['arms'][arm]['binding_events'] if event['start'] >= row['switch']]
    group_fits = [event for event in events if 'followup_positive' in event]
    return dict(result, postedit_group_nominated=nominations, group_approved_by_early=approvals_early,
                postedit_fits=len(events), early_recovered_group_fits=sum(event['matches'] > 0 for event in group_fits),
                proposed_group_fits=sum(event['binding'] for event in group_fits),
                coherent_fits=sum(event['coherent'] for event in group_fits),
                followup_positive=mean(event['followup_positive'] for event in group_fits) if group_fits else None,
                group_approved_by_final=approvals_final,
                operating_raw_histories=sum(row['arms'][arm]['any_raw_loss'] for row in rows),
                assessment_loss_histories=sum(any(score['raw_loss'] for score in row['arms'][arm]['scores'].values())
                                              for row in rows))


def verdict(panel, cells):
    expected = {(family, law, arm) for family in panel.FAMILIES for law in panel.regimes(family) for arm in ARMS}
    if len(cells) != len(expected) or {(row['family'], row['law'], row['arm']) for row in cells} != expected:
        raise ValueError('require the complete held-out law, family and service comparisons')
    protected = [row for row in cells if row['arm'] == PRIMARY and row['family'] != panel.REFUSAL]
    ordinary = [row for row in protected if row['law'] in REGIMES]
    adverse = [row for row in protected if row['law'] not in REGIMES]
    nominations = [row for row in ordinary if row['law'] == panel.NOMINATIONS[row['family']]]
    if (len(ordinary), len(adverse), len(nominations)) != (20, 8, 4):
        raise ValueError('require four previously unassessed families and all protected pressure laws')
    late = 'sampled', 'final'
    positive = [row['family'] for row in nominations
                if min(row[f'{phase}_lift'] for phase in late) >= LIFT
                and min(row[f'{phase}_lift_vs_grouped'] for phase in late) >= -LIFT
                and row['group_approved_by_final'] >= .10 * row['draws']]
    early_joint = {level: sum(row[f'early_joint_{level}'] for row in nominations) for level in (80, 90)}
    late_joint = {level: sum(all(row[f'{phase}_joint_{level}'] for phase in late) for row in ordinary) for level in (80, 90)}
    low_exposure = [dict(family=row['family'], law=row['law'], exposed=row['exposed']) for row in protected
                    if row['exposed'] and metric.live.upper_binomial(0, row['exposed'], TAIL) > HARM]
    gates = dict(transfer=len(positive) >= 2,
                 early_joint_80=early_joint[80] == len(nominations), late_joint_80=late_joint[80] == len(ordinary),
                 preservation=all(min(*(row[f'{phase}_lift'] for phase in PHASES),
                                      *(row[f'{phase}_lift_vs_grouped'] for phase in PHASES)) >= -LIFT for row in ordinary),
                 harm=all(row['unconditional_upper'] <= HARM
                          and (row['conditional_upper'] is None or row['conditional_upper'] <= HARM) for row in protected),
                 exposure_precision=not low_exposure and all(row['exposed'] for row in ordinary),
                 adverse_withdrawal=all(row['adverse_active_upper'] <= HARM for row in adverse),
                 stationary_alarm=all(row['alarm_upper'] <= HARM for row in ordinary if row['law'] == 'stationary'),
                 scope=all(row['paid_losses'] == row['scope_failures'] == 0 for row in protected),
                 refusal=all(row['refused'] == row['draws'] and row['refusal_upper'] <= HARM
                             for row in cells if row['family'] == panel.REFUSAL))
    return dict(passed=all(gates.values()), gates=gates, supported=positive, low_exposure=low_exposure,
                early_joint_80=early_joint[80], early_joint_90=early_joint[90], late_joint_80=late_joint[80], late_joint_90=late_joint[90])


def registration(panel):
    trial = SimpleNamespace(FAMILIES={name: SimpleNamespace(MEMORY_FAMILY=name) for name in panel.FAMILIES},
                            ARMS=ARMS, matrix=panel.matrix, case=partial(evaluate_case, panel.__name__))
    return patch.multiple(harness, SHARDS=SHARDS, trial=trial, seal=panel.lock, roster=panel.roster,
                          cell=partial(cell, panel), verdict=partial(verdict, panel))
