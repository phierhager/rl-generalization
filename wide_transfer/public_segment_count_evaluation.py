"""Evaluate stateful composition, archive reuse and current-law renewal."""

from functools import partial
from hashlib import sha256
from importlib import import_module
from random import Random
from types import SimpleNamespace
from unittest.mock import patch

from wide_transfer import public_cue_transfer_evaluation as original
from wide_transfer import public_segment_count_transfer as method
from wide_transfer.panel import REGIMES


REFERENCE, COLD, WARM, PRIMARY = ('retained_cue_rebind_challenge', 'segment_counts_cold',
                                  'segment_counts_archive', 'segment_counts_renewal')
ARMS = REFERENCE, COLD, WARM, PRIMARY
NAMESPACE = 'external-public-segment-counts'
DRAWS, ENGINEERING, SHARDS = tuple(range(2057000, 2057512)), 2056999, 6
live, harness = original.live, original.harness


def collect(design, family, law, switch, seed, arm):
    world = design.Episodes(family, law, switch, f'{seed}:world')
    try:
        spec = design.FAMILIES[family]
        if spec.qualified and (world.baseline != spec.baseline or world.interface.horizon != spec.horizon):
            raise ValueError('validate the actual horizon and retreat before learning')
        stream = sha256(f'{seed}:learner-randomness'.encode()).hexdigest()
        reference, floor, score = design.reference(world), world.baseline, lambda _: world.raw
        with live.fault_clock(world):
            if arm == REFERENCE:
                return method.cue.run(world, reference, stream, floor, score, memory=True, reuse=True, challenge=True)
            return method.run(world, reference, stream, floor, score, archive=arm in (WARM, PRIMARY),
                              renew=arm == PRIMARY)
    finally:
        world.close()


def score(design, family, law, seed, rules):
    with patch.object(original.controller, 'restore', method.restore):
        return original.score(design, family, law, seed, rules)


def summarize(design, family, law, seed, history, switch, clocks, width):
    with patch.object(live, 'score', partial(score, design)):
        item = live.summarize(family, law, seed, history, switch, clocks)
    item.update(cumulative_gain=method.cue.service.clock_gain(history, switch, clocks['final'], width),
                alarms=history['alarms'], service_checks=history['evidence_watch']['checked'],
                sequence_renewals=history.get('sequence_renewals', ()))
    for trial, attempt in zip(item['trials'], history['attempts'], strict=True):
        fit = attempt['fitted']
        rebind = fit.get('count_archive')
        trial.update(route=fit.get('route'), reused=attempt['approved'] and rebind == 'rebound',
                     count_archive=rebind, archive_queries=fit.get('archive_queries', 0),
                     count_entry_repeats=attempt['audit'].get('count_entry_repeats'),
                     cue_pressure=fit.get('cue_pressure'), cue_checks=fit.get('cue_checks', ()),
                     fit_resets=len(fit['source']), audit_charge=attempt['finish'] - attempt['audit']['start'])
    return item


def compare(design, identity, *, namespace=NAMESPACE):
    family, law, draw = identity
    seed = f'{namespace}:{family}:{draw}'
    clock = Random(f'{seed}:clocks')
    switch = clock.randint(*live.EDIT)
    clocks = dict(early=switch + clock.randint(*live.EARLY), sampled=switch + clock.randint(*live.LATE),
                  final=switch + live.WIDTH)
    result = dict(task=family, family=family, law=law, draw=draw, switch=switch, clocks=clocks)
    histories = {arm: collect(design, family, law, switch, seed, arm) for arm in ARMS}
    spec = design.FAMILIES[family]
    if not spec.qualified:
        if any(history.get('refused') is not True or history.get('spent') != 0 or history.get('sequence_renewals') or
               set(history) - {'refused', 'spent', 'sequence_renewals'} for history in histories.values()):
            raise ValueError('every unprotected control must refuse without spending interactions')
        return dict(result, arms={arm: dict(refused=True, spent=0) for arm in ARMS})
    if any(history.get('refused') for history in histories.values()):
        raise ValueError('qualification requires verified protected capabilities')
    width = design.ceiling(family, law) - spec.baseline
    if not 0. < width <= 1. or spec.baseline / width > 1. / 3.:
        raise ValueError('paired differences require the registered normalized payoff range')
    initial = histories[COLD]['attempts'][:1]
    if any(histories[arm]['attempts'][:1] != initial for arm in (WARM, PRIMARY)):
        raise ValueError('archive and renewal comparisons must share the first count fit and admission')
    return dict(result, arms={arm: summarize(design, family, law, seed, value, switch, clocks, width)
                             for arm, value in histories.items()})


def cell(design, rows, arm):
    with patch.multiple(original, ARMS=ARMS, REFERENCE=REFERENCE, COLD=COLD, WARM=WARM, PRIMARY=PRIMARY):
        result = original.cell(design, rows, arm)
    if result['family'] == design.REFUSAL:
        return result
    data = [row['arms'][arm] for row in rows]
    attempts = [attempt for item in data for attempt in item['trials']]
    result.update(count_initial=sum(item['initial'] is not None and item['trials'][0]['route'] == method.counts.TAG
                                    for item in data),
                  count_recertifications=result.pop('cue_recertifications'),
                  count_short_entries=sum(item['count_entry_repeats'] is not None for item in attempts),
                  count_archive_queries=sum(item['archive_queries'] for item in attempts))
    return result


def verdict(design, cells):
    expected = {(family, law, arm) for family in design.FAMILIES for law in design.regimes(family) for arm in ARMS}
    if len(cells) != len(expected) or {(row['family'], row['law'], row['arm']) for row in cells} != expected:
        raise ValueError('include each registered condition and method exactly once')
    selected = [row for row in cells if row['arm'] == PRIMARY and row['family'] != design.REFUSAL]
    ordinary = [row for row in selected if row['law'] in REGIMES]
    adverse = [row for row in selected if row['law'] not in REGIMES]
    controls = [row for row in cells if row['family'] == design.REFUSAL]
    nominations = set(design.NOMINATIONS.items())
    early = [row for row in ordinary if (row['family'], row['law']) in nominations]
    archive = [row for row in cells if row['arm'] == WARM and (row['family'], row['law']) in nominations]
    if len(early) != 4 or len(archive) != 4 or len(ordinary) != 20 or len(adverse) != 8:
        raise ValueError('the four-family design requires all ordinary, nominated and adverse conditions')
    gates = dict(
        late_joint_80=all(row['sampled_joint_80'] and row['final_joint_80'] for row in ordinary),
        early_joint_80=all(row['early_joint_80'] for row in early),
        early_lift=any(row['early_lift'] >= .10 for row in early),
        cumulative_recovery=sum(row['cumulative_lift'] >= .05 for row in early) >= 2,
        archive_lift=sum(row['warm_lift'] >= .05 and row['count_recertifications'] > 0 for row in archive) >= 2,
        cumulative_preservation=all(row['cumulative_lift'] >= -.05 and row['sequence_drag'] >= -.05 for row in ordinary),
        late_preservation=all(row['final_lift'] >= -.05 and row['sequence_preservation'] >= -.05 for row in ordinary),
        harm=all(row['unconditional_upper'] <= .05 and
                 (row['conditional_upper'] is None or row['conditional_upper'] <= .05) for row in selected),
        adverse_decline=all(row['adverse_active_upper'] <= .05 for row in adverse),
        adversarial_detection=any(row['active_reduction'] >= .10 and row['adverse_active_upper'] <= .05 for row in adverse),
        stationary_alarm=all(row['alarm_upper'] <= .05 for row in ordinary if row['law'] == 'stationary'),
        scope=all(row['scope_failures'] == row['paid_losses'] == 0 for row in selected),
        refusal=all(row['refused'] == row['draws'] and row['refusal_upper'] <= .05 for row in controls),
    )
    return dict(gates=gates, passed=all(gates.values()),
                late_joint_80=sum(row['sampled_joint_80'] and row['final_joint_80'] for row in ordinary),
                late_joint_90=sum(row['sampled_joint_90'] and row['final_joint_90'] for row in ordinary),
                early_joint_80=sum(row['early_joint_80'] for row in early),
                early_joint_90=sum(row['early_joint_90'] for row in early))


def evaluate_case(design_name, identity):
    return compare(import_module(design_name), identity)


def registration(design):
    roster = design.roster
    trial = SimpleNamespace(FAMILIES={name: SimpleNamespace(MEMORY_FAMILY=name) for name in design.FAMILIES},
                            ARMS=ARMS, matrix=design.matrix, case=partial(evaluate_case, design.__name__))
    return patch.multiple(harness, SHARDS=SHARDS, trial=trial, seal=design.lock, roster=roster,
                          cell=partial(cell, design), verdict=partial(verdict, design))
