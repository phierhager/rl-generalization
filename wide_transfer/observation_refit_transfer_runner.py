"""Evaluate a frozen fresh-fit challenge on a separate set of decision processes."""

from functools import partial
from importlib import import_module
from statistics import mean
from types import SimpleNamespace
from unittest.mock import patch

from wide_transfer import observation_binding_transfer_runner as statistics
from wide_transfer import observation_refit_challenge_development as development
from wide_transfer.panel import REGIMES


FRESH, PRIOR, PROFILE, PAYOFF = ARMS = development.ARMS
PRIMARY = PROFILE
PHASES, TAIL, LIFT, HARM = statistics.PHASES, statistics.TAIL, statistics.LIFT, statistics.HARM
metric, harness = statistics.metric, statistics.harness
NAMESPACE = 'held-out-observation-transport-fresh-fit-challenge'
SHARDS, ENGINEERING = 8, 2291199
DRAWS = tuple(range(2291200, 2292224))


def collect(design, identity, arm, namespace):
    candidate = {PROFILE: development.live.PROFILE, PAYOFF: development.live.PAYOFF}.get(arm)
    method = development.FreshChallenge(candidate) if candidate else None
    return development.live.collect(design, identity, arm, method=method, namespace=namespace)


def compare(design, identity, namespace=NAMESPACE):
    traces, shared = {}, None
    for arm in ARMS:
        header, traces[arm] = collect(design, identity, arm, namespace)
        if shared is not None and shared != header:
            raise ValueError('require the same law, draw, pressure, and decision clocks in each treatment')
        shared = header
    return dict(shared, arms=traces)


def evaluate_case(name, identity):
    return compare(import_module(name), identity)


def cell(design, rows, arm):
    with (patch.multiple(metric, ARMS=ARMS, REFERENCE=FRESH, COLD=FRESH, WARM=PRIOR, PRIMARY=PRIMARY, GAIN_TAIL=TAIL),
          patch.object(metric.live, 'TAIL', TAIL)):
        scored = metric.cell(design, rows, arm)
        if scored['family'] == design.REFUSAL:
            return scored
        for phase in ('early', *PHASES):
            scored[f'{phase}_lift_vs_prior'] = metric.lift(rows, arm, PRIOR, phase)
    events, approvals, early, final = [], [], 0, 0
    for row in rows:
        trace = row['arms'][arm]
        candidates = [event for event in trace['binding_events'] if event['start'] >= row['switch']]
        events.extend(candidates)
        starts = {event['start'] for event in candidates if event['accepted'] and event['mode'] == 'complete'}
        qualified = [trial for trial in trace['trials'] if trial['approval'] and trial['start'] in starts
                     and trial['route'] == development.live.live.TAG]
        if qualified:
            clock = min(trial['finish'] for trial in qualified)
            approvals.append(clock-row['switch'])
            early += clock <= row['clocks']['early']
            final += clock <= row['clocks']['final']
    return dict(scored, complete_banks=sum(bool(event.get('bank')) for event in events),
                complete_nominations=sum(event['accepted'] and event['mode']=='complete' for event in events),
                bound_recertified_by_early=early, bound_recertified_by_final=final,
                mean_bound_delay=mean(approvals) if approvals else None,
                operating_raw_histories=sum(row['arms'][arm]['any_raw_loss'] for row in rows),
                assessment_loss_histories=sum(any(score['raw_loss'] for score in row['arms'][arm]['scores'].values())
                                              for row in rows))


def verdict(design, cells):
    expected = {(family, law, arm) for family in design.FAMILIES for law in design.regimes(family) for arm in ARMS}
    if len(cells) != len(expected) or {(row['family'],row['law'],row['arm']) for row in cells} != expected:
        raise ValueError('require the complete held-out family, law, comparator and refusal roster')
    selected = [row for row in cells if row['arm']==PRIMARY and row['family']!=design.REFUSAL]
    ordinary = [row for row in selected if row['law'] in REGIMES]
    adverse = [row for row in selected if row['law'] not in REGIMES]
    nominated = [row for row in ordinary if row['law']==design.NOMINATIONS[row['family']]]
    pure = [row for row in nominated if row['family'] in design.PURE_READOUT]
    if (len(ordinary),len(adverse),len(nominated),len(pure)) != (20,8,4,2):
        raise ValueError('require four later-selected families and both pure recodings')
    late = 'sampled', 'final'
    supported = [row['family'] for row in pure if min(row[f'{phase}_lift'] for phase in late)>=LIFT
                 and min(row[f'{phase}_lift_vs_prior'] for phase in late)>=-LIFT and row['bound_recertified_by_final']>=.10*row['draws']]
    early_joint = {v:sum(row[f'early_joint_{v}'] for row in nominated) for v in (80,90)}
    late_joint = {v:sum(all(row[f'{phase}_joint_{v}'] for phase in late) for row in ordinary) for v in (80,90)}
    low_exposure=[dict(family=row['family'],law=row['law'],exposed=row['exposed']) for row in selected
                  if row['exposed'] and metric.live.upper_binomial(0,row['exposed'],TAIL)>HARM]
    preserved = [row for row in ordinary if row not in pure]
    gates = dict(transfer=len(supported)==len(pure), early_joint_80=early_joint[80]==len(nominated),
                 late_joint_80=late_joint[80]==len(ordinary),
                 preservation=all(min(*(row[f'{phase}_lift'] for phase in PHASES),
                                      *(row[f'{phase}_lift_vs_prior'] for phase in PHASES))>=-LIFT for row in preserved),
                 harm=all(row['unconditional_upper']<=HARM and (row['conditional_upper'] is None or row['conditional_upper']<=HARM)
                          for row in selected), exposure_precision=not low_exposure and all(row['exposed'] for row in ordinary),
                 adverse_withdrawal=all(row['adverse_active_upper']<=HARM for row in adverse),
                 stationary_alarm=all(row['alarm_upper']<=HARM for row in ordinary if row['law']=='stationary'),
                 scope=all(row['paid_losses']==row['scope_failures']==0 for row in selected),
                 refusal=all(row['refused']==row['draws'] and row['refusal_upper']<=HARM
                             for row in cells if row['family']==design.REFUSAL))
    return dict(passed=all(gates.values()),gates=gates,supported=supported,low_exposure=low_exposure,
                early_joint_80=early_joint[80],early_joint_90=early_joint[90],late_joint_80=late_joint[80],late_joint_90=late_joint[90])


def registration(design):
    trial=SimpleNamespace(FAMILIES={name:SimpleNamespace(MEMORY_FAMILY=name) for name in design.FAMILIES},
                          ARMS=ARMS, matrix=design.matrix, case=partial(evaluate_case,design.__name__))
    return patch.multiple(harness, SHARDS=SHARDS, trial=trial, seal=design.lock, roster=design.roster,
                          cell=partial(cell,design), verdict=partial(verdict,design))
