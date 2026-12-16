"""Score numeric transition-triggered pressure on an external panel."""

from functools import partial
from importlib import import_module
from statistics import mean
from types import SimpleNamespace
from unittest.mock import patch

from wide_transfer import live_numeric_transition_pressure_development as learner
from wide_transfer import live_report_group_runner as previous
from wide_transfer.panel import REGIMES
from wide_transfer.reset_role_evaluation import paired_lower


CONTROL, SCHEDULED, PRIMARY = ARMS = learner.CONTROL, learner.SCHEDULED, learner.PRESSURE
NAMESPACE = 'held-out-live-numeric-transition-pressure'
SHARDS, ENGINEERING = 8, 2306999
DRAWS = tuple(range(2307000, 2308024))
TAIL, LIFT, HARM = previous.TAIL, previous.LIFT, previous.HARM
PHASES, metric, harness = previous.PHASES, previous.metric, previous.harness
DETECTION_CLOCK = 4096


def evaluate_case(module, identity):
    return learner.paired(import_module(module), identity, NAMESPACE, add_scheduled=True)


def early_clean_loss_detection(row, arm):
    trace = row['arms'][arm]
    return not trace['any_raw_loss'] and any(
        row['switch'] <= time <= row['switch'] + DETECTION_CLOCK for time, _ in trace['alarms'])


def cell(design, rows, arm):
    with (patch.multiple(metric, ARMS=ARMS, REFERENCE=CONTROL, COLD=CONTROL, WARM=SCHEDULED, PRIMARY=PRIMARY, GAIN_TAIL=TAIL),
          patch.object(metric.live, 'TAIL', TAIL)):
        result = metric.cell(design, rows, arm)
        if result['family'] != design.REFUSAL:
            result.update({f'{phase}_lift_vs_grouped': metric.lift(rows, arm, SCHEDULED, phase)
                           for phase in ('early', *PHASES)})
    if result['family'] == design.REFUSAL:
        return result
    counts = dict(transition_alarm=0, fresh_pressure_review=0, early_pressure_veto=0,
                  checked_repair_early=0, checked_repair_sampled=0, checked_repair_final=0)
    charges, outcomes, original, scheduled = [], [], [], []
    for row in rows:
        trace, switch = row['arms'][arm], row['switch']
        recorded = trace.get('numeric_transition_alarms', ())
        review = trace.get('triggered_pressure', ())
        post = [event for event in review if event['start'] >= switch]
        raw = [event for event in post if event['cause'] == 'command_pair_pressure_loss']
        starts = {event['finish'] for event in raw}
        counts['transition_alarm'] += any(time >= switch for time in recorded)
        counts['fresh_pressure_review'] += any(event['receipts'] for event in post)
        counts['early_pressure_veto'] += any(finish <= switch + DETECTION_CLOCK for finish in starts)
        charges.append(sum(event['finish'] - event['start'] for event in review))
        checked = [trial['finish'] for trial in trace['trials']
                   if trial['start'] in starts and trial['approval'] and trial['repair_challenges']]
        for phase in ('early', 'sampled', 'final'):
            counts[f'checked_repair_{phase}'] += any(finish <= row['clocks'][phase] for finish in checked)
        outcomes.append(int(early_clean_loss_detection(row, arm)))
        original.append(int(early_clean_loss_detection(row, CONTROL)))
        scheduled.append(int(early_clean_loss_detection(row, SCHEDULED)))
    original_lift = paired_lower([a - b for a, b in zip(outcomes, original, strict=True)], TAIL)
    scheduled_lift = paired_lower([a - b for a, b in zip(outcomes, scheduled, strict=True)], TAIL)
    return dict(result, **counts, timely_withdrawal=sum(outcomes), timely_lift=original_lift,
                timely_lift_vs_scheduled=scheduled_lift, pressure_review_charge=mean(charges))


def verdict(design, cells):
    measurements = [dict(row, group_approved_by_final=row.get('checked_repair_final', 0)) for row in cells]
    with patch.multiple(previous, CONTROL=CONTROL, GROUPED=SCHEDULED, PRIMARY=PRIMARY, ARMS=ARMS):
        result = previous.verdict(design, measurements)
    adverse = [row for row in cells if row['arm'] == PRIMARY and row['family'] != design.REFUSAL
               and row['law'] not in REGIMES]
    supported = sorted({row['family'] for row in adverse
                        if min(row['timely_lift'], row['timely_lift_vs_scheduled']) >= .05
                        and row['early_pressure_veto'] >= .10 * row['draws']})
    result['pressure_support'] = supported
    result['gates']['timely_pressure'] = len(supported) >= 2
    result['passed'] = all(result['gates'].values())
    return result


def registration(design):
    sample = SimpleNamespace(FAMILIES={name: SimpleNamespace(MEMORY_FAMILY=name) for name in design.FAMILIES},
                             ARMS=ARMS, matrix=design.matrix, case=partial(evaluate_case, design.__name__))
    return patch.multiple(harness, SHARDS=SHARDS, trial=sample, seal=design.lock, roster=design.roster,
                          cell=partial(cell, design), verdict=partial(verdict, design))
