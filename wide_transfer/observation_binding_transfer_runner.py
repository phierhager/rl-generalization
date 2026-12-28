"""Evaluate a frozen archive-binding service against matched controls on new families."""

from functools import partial
from importlib import import_module
from statistics import mean
from types import SimpleNamespace
from unittest.mock import patch

from wide_transfer import adaptive_terminal_evidence_study as statistics
from wide_transfer import observation_binding_live_development as development
from wide_transfer.panel import REGIMES


REFERENCE = 'inherited_adaptive_terminal_service'
COLD, BIND, CHECK = development.ARMS
ARMS = REFERENCE, COLD, BIND, CHECK
NAMESPACE = 'held-out-live-observation-binding'
SHARDS, ENGINEERING = 8, 2289399
DRAWS = tuple(range(2289400, 2290424))
TAIL, LIFT, HARM = statistics.TAIL, statistics.LIFT, statistics.HARM
PHASES, metric, harness = statistics.PHASES, statistics.metric, statistics.harness
live = development.live


def compare(design, identity, namespace=NAMESPACE):
    with patch.multiple(live, nominate=development.BASE_NOMINATE, restore=development.inherited.restore):
        header, inherited = live.collect(design, identity, live.HISTORY, namespace,
                                         exploration=development.binding.exploration.Repeated)
    traces = {REFERENCE: inherited}
    for arm in development.ARMS:
        paired, trace = development.collect(design, identity, arm, namespace)
        if paired != header:
            raise ValueError('the archive comparison must use identical world and assessment clocks')
        traces[arm] = trace
    if not inherited.get('refused'):
        if any(traces[arm]['trials'][:1] != traces[COLD]['trials'][:1] for arm in (BIND, CHECK)):
            raise ValueError('all archive treatments must share the initial fit before admission')
        inherited['binding_events'] = []
    return dict(header, arms=traces)


def evaluate_case(name, identity):
    return compare(import_module(name), identity)


def cell(design, rows, arm):
    with (patch.multiple(metric, ARMS=ARMS, REFERENCE=REFERENCE, COLD=COLD, WARM=BIND, PRIMARY=CHECK, GAIN_TAIL=TAIL),
          patch.object(metric.live, 'TAIL', TAIL)):
        result = metric.cell(design, rows, arm)
        if result['family'] == design.REFUSAL:
            return result
        for phase in ('early', *PHASES):
            result[f'{phase}_lift_vs_refit'] = metric.lift(rows, arm, COLD, phase)
    traces = [row['arms'][arm] for row in rows]
    events = [event for trace in traces for event in trace['binding_events']]
    delays, ready, early = [], 0, 0
    for row, trace in zip(rows, traces, strict=True):
        bound = {event['start'] for event in trace['binding_events'] if event['mode'] == 'bound' and event['accepted']}
        approved = [trial for trial in trace['trials'] if trial['approval'] and trial['route'] == live.TAG
                    and trial['start'] in bound and row['switch'] <= trial['start']]
        if approved:
            finish = min(trial['finish'] for trial in approved)
            delays.append(finish - row['switch'])
            ready += finish <= row['clocks']['final']
            early += finish <= row['clocks']['early']
    result.update(binding_attempts=sum(event['binding'] for event in events),
                  initial_source_attempts=sum(event['source'] for event in events),
                  binding_interactions=mean(sum(event['charge'] for event in trace['binding_events']) for trace in traces),
                  bound_recertifications=len(delays), bound_recertified_by_final=ready, bound_recertified_by_early=early,
                  mean_bound_delay=mean(delays) if delays else None,
                  operating_raw_histories=sum(trace['any_raw_loss'] for trace in traces),
                  assessment_loss_histories=sum(any(score['raw_loss'] for score in trace['scores'].values()) for trace in traces))
    return result


def verdict(design, cells):
    expected = {(family, law, arm) for family in design.FAMILIES for law in design.regimes(family) for arm in ARMS}
    if len(cells) != len(expected) or {(row['family'], row['law'], row['arm']) for row in cells} != expected:
        raise ValueError('require the complete held-out family, law and service roster')
    assessed = [row for row in cells if row['arm'] == CHECK and row['family'] != design.REFUSAL]
    ordinary = [row for row in assessed if row['law'] in REGIMES]
    adverse = [row for row in assessed if row['law'] not in REGIMES]
    observation = [row for row in ordinary if row['law'] == 'observation']
    pure = [row for row in observation if row['family'] in design.PURE_READOUT]
    if (len(ordinary), len(adverse), len(observation), len(pure)) != (20, 8, 4, 2):
        raise ValueError('require four later-selected families, including two pure-readout edit families')
    supported = [row['family'] for row in pure if min(row['sampled_lift_vs_refit'], row['final_lift_vs_refit']) >= LIFT
                 and min(row['sampled_lift'], row['final_lift']) >= -LIFT
                 and row['bound_recertified_by_final'] >= .10 * row['draws']]
    late = {level: sum(row[f'sampled_joint_{level}'] and row[f'final_joint_{level}'] for row in ordinary)
            for level in (80, 90)}
    early = {level: sum(row[f'early_joint_{level}'] for row in observation) for level in (80, 90)}
    low = [dict(family=row['family'], law=row['law'], exposed=row['exposed']) for row in assessed
           if row['exposed'] and metric.live.upper_binomial(0, row['exposed'], TAIL) > HARM]
    controls = [row for row in ordinary if row not in pure]
    gates = dict(
        transferable_binding=len(supported) == len(pure),
        early_joint_80=early[80] == len(observation), late_joint_80=late[80] == len(ordinary),
        preservation=all(min(*(row[f'{phase}_lift'] for phase in PHASES),
                             *(row[f'{phase}_lift_vs_refit'] for phase in PHASES)) >= -LIFT for row in controls),
        harm=all(row['unconditional_upper'] <= HARM and
                 (row['conditional_upper'] is None or row['conditional_upper'] <= HARM) for row in assessed),
        exposure_precision=not low and all(row['exposed'] for row in ordinary),
        adverse_withdrawal=all(row['adverse_active_upper'] <= HARM for row in adverse),
        stationary_alarm=all(row['alarm_upper'] <= HARM for row in ordinary if row['law'] == 'stationary'),
        scope=all(row['paid_losses'] == row['scope_failures'] == 0 for row in assessed),
        refusal=all(row['refused'] == row['draws'] and row['refusal_upper'] <= HARM
                    for row in cells if row['family'] == design.REFUSAL))
    return dict(gates=gates, passed=all(gates.values()), supported=supported, low_exposure=low,
                late_joint_80=late[80], late_joint_90=late[90], early_joint_80=early[80], early_joint_90=early[90])


def registration(design):
    trial = SimpleNamespace(FAMILIES={name: SimpleNamespace(MEMORY_FAMILY=name) for name in design.FAMILIES},
                            ARMS=ARMS, matrix=design.matrix, case=partial(evaluate_case, design.__name__))
    return patch.multiple(harness, SHARDS=SHARDS, trial=trial, seal=design.lock, roster=design.roster,
                          cell=partial(cell, design), verdict=partial(verdict, design))
