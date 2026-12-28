"""Compare diagnosis and checked reply repair behind the full protected portfolio."""

from contextlib import nullcontext
from functools import partial
from importlib import import_module
from statistics import mean
from types import SimpleNamespace
from unittest.mock import patch

from wide_transfer import completed_window_command_repair as recovery
from wide_transfer import delayed_feedback_live_development as delayed
from wide_transfer import variable_commitment_transfer_runner as previous


REFERENCE, WATCH, REPLY, PRIMARY = ARMS = ('previous_complete_portfolio', 'structural_reply_watch',
                                             'checked_reply_repair', 'checked_reply_repair_and_delayed_feedback')
SHARDS, DRAWS, ENGINEERING = 8, tuple(range(2264000, 2264512)), 2263999
NAMESPACE = 'held-out-structural-reply-recovery'
harness, comparator = previous.harness, previous.comparator


def compare(design, identity, namespace=NAMESPACE):
    shared, outcomes = None, {}
    for arm in ARMS:
        use_repair = arm in (REPLY, PRIMARY)
        watch = (recovery.checked_recovery(watch_commands=True, repair_frame=use_repair, repair_commands=use_repair)
                 if arm != REFERENCE else nullcontext(({}, {}, {})))
        delay_counts = delayed.delay_counts() if arm == PRIMARY else {}
        extension = delayed.checked_delay_route(delay_counts) if arm == PRIMARY else nullcontext()
        with watch as (frame, markers, commands), extension:
            row, variable = previous.live.run(design, identity, previous.PRIMARY, namespace, after_windows=True)
        result, = row.pop('arms').values()
        if shared is not None and row != shared:
            raise ValueError('recovery policies must have identical worlds and checkpoint clocks')
        if not result.get('refused'):
            result['variable_commitments'] = variable
            result['structural_recovery'] = dict(**frame, **markers, **commands)
            result['delayed_feedback'] = delay_counts
        outcomes[arm], shared = result, row
    return dict(shared, arms=outcomes)


def cell(design, rows, arm):
    metric = comparator.statistic
    with patch.multiple(metric, ARMS=ARMS, REFERENCE=REFERENCE, COLD=WATCH, WARM=WATCH, PRIMARY=PRIMARY):
        values = metric.cell(design, rows, arm)
    if values['family'] == design.REFUSAL:
        return values
    evidence = [row['arms'][arm]['structural_recovery'] for row in rows]
    delay = [row['arms'][arm]['delayed_feedback'] for row in rows]
    values.update(frame_alarm_draws=sum(bool(item.get('frame_alarms')) for item in evidence),
                  command_alarm_draws=sum(bool(item.get('permutation_alarms')) for item in evidence),
                  frame_proposal_draws=sum(bool(item.get('marker_nominations')) for item in evidence),
                  command_proposal_draws=sum(bool(item.get('permutation_nominations')) for item in evidence),
                  delay_identified_draws=sum(bool(item.get('delay_checks')) for item in delay),
                  delay_proposal_draws=sum(bool(item.get('nominations')) for item in delay),
                  delay_final_active=sum(previous.live.slot.routes.active_route(row, arm, 'final') == delayed.TAG
                                         for row in rows),
                  new_repair_charge=mean(item.get('marker_charge', 0) + item.get('permutation_charge', 0)
                                         for item in evidence))
    for phase in ('early', 'sampled', 'final', 'cumulative'):
        values[f'{phase}_lift_vs_full_fit'] = metric.lift(rows, arm, WATCH, phase)
        values[f'{phase}_lift_vs_reply_repair'] = metric.lift(rows, arm, REPLY, phase)
    return values


def verdict(design, cells):
    prepared = [dict(cell, pattern_final_active=0) for cell in cells]
    with patch.multiple(comparator, ARMS=ARMS, REFERENCE=REFERENCE, SHORT=WATCH, PRIMARY=PRIMARY):
        result = comparator.verdict(design, prepared)
    gates = result['gates']
    del gates['pattern_transfer'], gates['shortened_fit']
    diagnosed, reassigned = [], []
    for law, names in (('observation', ('frame_alarm_draws', 'frame_proposal_draws')),
                       ('actions', ('command_alarm_draws', 'command_proposal_draws'))):
        candidates = [row for row in cells if row['family'] in design.NOMINATIONS
                      and row['law'] == law == design.NOMINATIONS[row['family']]]
        watch, = (row for row in candidates if row['arm'] == WATCH)
        repaired, = (row for row in candidates if row['arm'] == REPLY)
        alarm, proposal = names
        if watch[alarm] >= .5 * watch['draws'] and watch['early_lift'] >= .05:
            diagnosed.append(watch['family'])
        if (repaired[proposal] >= .25 * repaired['draws'] and repaired['early_lift_vs_full_fit'] >= .05
                and min(repaired['sampled_lift_vs_full_fit'], repaired['final_lift_vs_full_fit']) >= -.05):
            reassigned.append(repaired['family'])
    ordinary = [row for row in cells if row['arm'] == PRIMARY and row['family'] in design.NOMINATIONS
                and row['law'] in ('stationary', 'dynamics', 'objective', 'observation', 'actions')]
    feedback, = (row for row in ordinary if row['law'] == 'objective' == design.NOMINATIONS[row['family']])
    delay_late = min(feedback[f'{phase}_lift_vs_reply_repair'] for phase in ('sampled', 'final', 'cumulative'))
    gains_preserved = all(min(row[f'{phase}_lift_vs_reply_repair'] for phase in ('sampled', 'final', 'cumulative')) >= -.05
                          for row in ordinary)
    gates['preservation'] &= gains_preserved
    gates.update(structural_detection=len(diagnosed) == 2, archive_reassignment=bool(reassigned),
                 delayed_feedback_transfer=feedback['delay_final_active'] >= .25 * feedback['draws'] and delay_late >= .05)
    return dict(result, passed=all(gates.values()), transferred=sorted(diagnosed), faster=sorted(reassigned))


def evaluate_case(design_name, identity):
    return compare(import_module(design_name), identity)


def registration(design):
    roster = SimpleNamespace(FAMILIES={name: SimpleNamespace(MEMORY_FAMILY=name) for name in design.FAMILIES},
                             ARMS=ARMS, matrix=design.matrix, case=partial(evaluate_case, design.__name__))
    return patch.multiple(harness, SHARDS=SHARDS, trial=roster, seal=design.lock, roster=design.roster,
                          cell=partial(cell, design), verdict=partial(verdict, design))


if __name__ == '__main__':
    with patch.multiple(comparator, registration=registration, __doc__=__doc__):
        comparator.main()
