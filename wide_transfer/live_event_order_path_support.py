"""Distinguish support under passive scouting and the realized ordered query bank."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import approval_freshness_attribution as freshness
from wide_transfer import live_event_order_external as design
from wide_transfer import observation_refit_external_path_support as support
from wide_transfer.live_event_order_development import backed_starts, event, live, ordered, phase


def final_admission(row):
    trace = row['arms'][design.study.PRIMARY]
    return max((trial for trial in trace['trials'] if trial['approval'] and trial['finish'] <= row['clocks']['final']),
               key=lambda trial: trial['finish'])


def event_backed(row):
    trace = row['arms'][design.study.PRIMARY]
    trial = final_admission(row)
    return trial['route']==live.TAG and trial['start'] in backed_starts(trace['binding_events'])


def roster(directory):
    counts = Counter()
    for row in freshness.verified_rows(design, directory):
        family, law, draw = (row[key] for key in ('family', 'law', 'draw'))
        if law != design.NOMINATIONS[family] or not row['arms'][design.study.PRIMARY]['scores']['final']['active']:
            continue
        shard = (draw - design.DRAWS[0]) % design.SHARDS
        key = family, law, shard
        cohorts = [name for name, eligible in (('active', True), ('event_backed', event_backed(row)))
                   if eligible and counts[key, name] < 2]
        for name in cohorts:
            counts[key, name] += 1
        if cohorts:
            yield row, shard, ' '.join(cohorts)


def matches(actor, trajectory, requests):
    state = actor.representation.start(trajectory.observation)
    for (remaining, executed, outcome), action in zip(trajectory.trace, requests, strict=True):
        if actor.action(state, remaining) != action:
            return False
        state = actor.representation.advance(state, executed, outcome.observation)
    return True


def replay(item):
    row, shard, cohort = item
    family, law, draw = (row[key] for key in ('family', 'law', 'draw'))
    arm = design.study.PRIMARY
    signed = row['arms'][arm]
    admission = final_admission(row)
    events = {event['start']: event for event in signed['binding_events']}
    fit = events.get(admission['start']) if admission['route'] == live.TAG else None
    evidence, programs = [], defaultdict(list)
    gather, sample = live.evidence.Trials.gather, live.evidence.Trials.sample
    start = None

    def record_scout(trials, actor, count, stage):
        nonlocal start
        if stage == 'group_stage_scout' and count == ordered.SCOUT:
            start = trials.world.spent
        return gather(trials, actor, count, stage)

    def record_query(trials, actor, stage):
        nonlocal start
        result = sample(trials, actor, stage)
        probe = isinstance(getattr(actor, 'base', None), (event.OrderedPolicy, phase.reports.GroupedPolicy))
        if (result is not None and start is not None and probe
                and stage in ('live_ordered_binding_query', 'checked_group_binding_fit')):
            programs[start].append(actor)
        if stage == 'observation_binding_return_screen':
            start = None
        return result

    learner = design.study.learner
    attempt = learner.Attempt(arm)
    with (support.capture_final(evidence), patch.object(live.evidence.Trials, 'gather', record_scout),
          patch.object(live.evidence.Trials, 'sample', record_query),
          patch.object(learner.parents, 'restore', learner.restore)):
        header, actual = learner.parents.collect(design, (family, law, draw), arm, method=attempt,
                                                 namespace=design.study.NAMESPACE)
    if (json.loads(json.dumps(header)) != {key: value for key, value in row.items() if key != 'arms'}
            or json.loads(json.dumps(actual)) != signed or len(evidence) != support.terminal.ASSESSMENTS):
        raise ValueError('measurement must preserve the complete signed outcome')
    candidates = programs[admission['start']] if fit is not None else []
    measured = fit is not None
    if measured:
        expected = fit.get('ordered_queries', 0) if fit.get('ordered', False) else phase.QUERIES * fit.get('coherent', False)
        if expected != len(candidates):
            raise ValueError('require every realized deterministic query program for the active fit')
    floor = design.FAMILIES[family].baseline
    width = design.ceiling(family, law) - floor
    share = signed['scores']['final']['share']
    outcomes = Counter()
    gains, losses = Counter(), Counter()
    for trajectory, paid, _, verified, requests in evidence:
        if not verified:
            raise ValueError('require every independent assessment to be authenticated')
        status = support.support(trajectory, requests)
        value = (paid-floor) * share / (width * len(evidence))
        outcomes[status] += 1
        gains[status] += value
        losses[status] += paid < floor
        if measured and status == 'zero_propensity':
            covered = any(matches(policy, trajectory, requests) for policy in candidates)
            label = 'query_supported' if covered else 'still_unsupported'
            outcomes[label] += 1
            gains[label] += value
            losses[label] += paid < floor
    total = sum(gains[status] for status in ('zero_propensity','compatible','early_retreat'))
    if not isclose(total, signed['scores']['final']['gain'], abs_tol=1e-12):
        raise ValueError('the trajectory components must recover the signed final gain')
    source = (json.dumps(row, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n').encode()
    return dict(family=family, law=law, draw=draw, shard=shard, arm=arm, cohort=cohort, gain=total,
                assessments=len(evidence), fit_observed=measured, queried_programs=len(candidates),
                fit_after_change=admission['start'] >= row['switch'] if measured else None,
                source_sha256=sha256(source).hexdigest(),
                **{status:outcomes[status] for status in ('zero_propensity','compatible','early_retreat')},
                **{status+'_gain':gains[status] for status in ('zero_propensity','compatible','early_retreat')},
                **{status+'_losses':losses[status] for status in ('zero_propensity','compatible','early_retreat')},
                **{status:outcomes[status] if measured else None for status in ('query_supported','still_unsupported')},
                **{status+'_gain':gains[status] if measured else None for status in ('query_supported','still_unsupported')},
                **{status+'_losses':losses[status] if measured else None for status in ('query_supported','still_unsupported')})


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--verified-report', type=Path, required=True)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--workers', type=int, default=6)
    args = cli.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, list(pool.map(replay, roster(args.verified_report))))
