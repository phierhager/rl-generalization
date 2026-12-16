"""Evaluate frozen joint event credit with the adaptive terminal control."""

from functools import partial
from importlib import import_module
from statistics import mean
from types import SimpleNamespace
from unittest.mock import patch

from wide_transfer import adaptive_terminal_evidence_study as statistics
from wide_transfer import history_refinement_live_development as refinement
from wide_transfer import paired_event_live_development as paired
from wide_transfer.panel import REGIMES


CONTROL, ADDITIVE, JOINT = ARMS = (refinement.MORE, paired.ADDITIVE, paired.JOINT)
NAMESPACE = 'held-out-candidate-pair-credit'
SHARDS, ENGINEERING = 8, 2284899
DRAWS = tuple(range(2284900, 2285924))
TAIL, LIFT, HARM = statistics.TAIL, statistics.LIFT, statistics.HARM
PHASES, metric, harness = statistics.PHASES, statistics.metric, statistics.harness
live = refinement.live


def compare(design, identity, namespace=NAMESPACE):
    base = partial(refinement.nominate, arm=refinement.MORE)
    with (patch.multiple(paired, panel=design, ORIGINAL_NOMINATION=base, ORIGINAL_RESTORE=refinement.restore),
          patch.multiple(live, nominate=base, restore=refinement.restore)):
        row = paired.compare(identity, namespace)
    controls = row['arms'].pop(paired.SHORT)
    row['arms'][CONTROL] = controls
    for trace in row['arms'].values():
        if not trace.get('refused'):
            trace['paired_nomination'] = sorted(trace['paired_nomination'].items())
    return row


def evaluate_case(name, identity):
    return compare(import_module(name), identity)


def pair_trials(trace):
    nominated = {start for start, phase in trace['paired_nomination'] if phase == 'pair_screen_passed'}
    return [trial for trial in trace['trials'] if trial['approval'] and trial['route'] == live.TAG
            and trial['start'] in nominated]


def cell(design, rows, arm):
    with (patch.multiple(metric, ARMS=ARMS, REFERENCE=CONTROL, COLD=ADDITIVE, WARM=ADDITIVE,
                         PRIMARY=JOINT, GAIN_TAIL=TAIL), patch.object(metric.live, 'TAIL', TAIL)):
        result = metric.cell(design, rows, arm)
        if result['family'] == design.REFUSAL:
            return result
        for phase in PHASES:
            result[f'{phase}_lift_vs_additive'] = metric.lift(rows, arm, ADDITIVE, phase)
    traces = [row['arms'][arm] for row in rows]
    stages = [stage for trace in traces for _, stage in trace['paired_nomination']]
    approvals = [pair_trials(trace) for trace in traces]
    repairs = []
    for row, trace in zip(rows, traces, strict=True):
        finished = [trial['finish'] - row['switch'] for trial in trace['trials']
                    if trial['approval'] and row['switch'] <= trial['start']]
        repairs.append(min(finished, default=None))
    renewed = [delay for delay in repairs if delay is not None]
    result.update(
        pair_order_declines=stages.count('pair_no_order'), pair_budget_declines=stages.count('pair_budget_limited'),
        pair_ordinary_declines=stages.count('pair_ordinary_declined'),
        pair_omission_declines=stages.count('pair_omission_declined'), pair_unidentified=stages.count('pair_unidentified'),
        pair_screens=sum(stage.startswith('pair_screen') for stage in stages),
        pair_nominations=stages.count('pair_screen_passed'),
        pair_challenge_declines=sum(phase == 'pair_screen_passed' and
                                    not any(item['start'] == start and item['stage'] == phase
                                            for item in trace['history_return'])
                                    for trace in traces for start, phase in trace['paired_nomination']),
        pair_approved=sum(map(len, approvals)), draws_pair_approved=sum(bool(items) for items in approvals),
        pair_repairs=sum(any(trial['start'] >= row['switch'] for trial in items)
                         for row, items in zip(rows, approvals, strict=True)),
        recertified=len(renewed), mean_recertification_delay=mean(renewed) if renewed else None,
        early_recertified=sum(delay is not None and row['switch'] + delay <= row['clocks']['early']
                              for row, delay in zip(rows, repairs, strict=True)),
        operating_raw_histories=sum(trace['any_raw_loss'] for trace in traces),
        assessment_loss_histories=sum(any(score['raw_loss'] for score in trace['scores'].values()) for trace in traces))
    return result


def verdict(design, cells):
    expected = {(family, law, arm) for family in design.FAMILIES for law in design.regimes(family) for arm in ARMS}
    if len(cells) != len(expected) or {(row['family'], row['law'], row['arm']) for row in cells} != expected:
        raise ValueError('require one outcome per registered family, law, and arm')
    protected = [row for row in cells if row['family'] != design.REFUSAL]
    primary = [row for row in protected if row['arm'] == JOINT]
    ordinary = [row for row in primary if row['law'] in REGIMES]
    adverse = [row for row in primary if row['law'] not in REGIMES]
    nominees = [row for row in ordinary if row['law'] == design.NOMINATIONS[row['family']]]
    if (len(ordinary), len(adverse), len(nominees), len(design.CONCENTRATED)) != (20, 8, 4, 2):
        raise ValueError('require the complete ordinary, adverse, and mechanism roster')
    transfer = [row['family'] for row in nominees if row['family'] in design.CONCENTRATED
                and min(row[f'{phase}_lift'] for phase in PHASES) >= LIFT
                and row['final_lift_vs_additive'] >= LIFT and row['draws_pair_approved'] >= .10 * row['draws']]
    late = {level: sum(row[f'sampled_joint_{level}'] and row[f'final_joint_{level}'] for row in ordinary)
            for level in (80, 90)}
    early = {level: sum(row[f'early_joint_{level}'] for row in nominees) for level in (80, 90)}
    unresolved = [dict(family=row['family'], law=row['law'], arm=row['arm'], exposed=row['exposed'])
                  for row in protected if row['exposed'] and metric.live.upper_binomial(0, row['exposed'], TAIL) > HARM]
    gates = dict(
        concentrated_transfer=bool(transfer),
        preservation=all(min(row[f'{phase}_lift'] for phase in PHASES) >= -LIFT for row in ordinary),
        early_joint_80=early[80] == len(nominees), late_joint_80=late[80] == len(ordinary),
        harm=all(row['unconditional_upper'] <= HARM and
                 (row['conditional_upper'] is None or row['conditional_upper'] <= HARM) for row in protected),
        exposure_precision=not unresolved,
        adverse_withdrawal=all(row['adverse_active_upper'] <= HARM for row in adverse),
        stationary_alarm=all(row['alarm_upper'] <= HARM for row in ordinary if row['law'] == 'stationary'),
        scope=all(row['paid_losses'] == row['scope_failures'] == 0 for row in protected),
        refusal=all(row['refused'] == row['draws'] and row['refusal_upper'] <= HARM
                    for row in cells if row['family'] == design.REFUSAL))
    return dict(gates=gates, passed=all(gates.values()), supported=transfer, low_exposure=unresolved,
                late_joint_80=late[80], late_joint_90=late[90], early_joint_80=early[80], early_joint_90=early[90])


def registration(design):
    trial = SimpleNamespace(FAMILIES={name: SimpleNamespace(MEMORY_FAMILY=name) for name in design.FAMILIES},
                            ARMS=ARMS, matrix=design.matrix, case=partial(evaluate_case, design.__name__))
    return patch.multiple(harness, SHARDS=SHARDS, trial=trial, seal=design.lock, roster=design.roster,
                          cell=partial(cell, design), verdict=partial(verdict, design))
