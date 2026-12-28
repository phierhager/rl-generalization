"""Measure which active frame-memory trajectories were reached by protected probes."""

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
from wide_transfer import checked_frame_memory as memory
from wide_transfer import live_frame_memory_external as design
from wide_transfer import observation_refit_external_path_support as support
from wide_transfer.live_event_order_development import event, live, ordered, phase
from wide_transfer.live_event_order_path_support import matches
from wide_transfer.live_frame_memory_development import framed_starts
from wide_transfer.panel import FALLBACK


STATUSES = 'compatible', 'zero_propensity', 'early_retreat'


def final_admission(row):
    trace = row['arms'][design.study.PRIMARY]
    return max((trial for trial in trace['trials'] if trial['approval'] and trial['finish'] <= row['clocks']['final']),
               key=lambda trial: trial['finish'])


def roster(path):
    selected = Counter()
    for row in freshness.verified_rows(design, path):
        family, law, draw = row['family'], row['law'], row['draw']
        trace = row['arms'][design.study.PRIMARY]
        if law != design.NOMINATIONS[family] or not trace['scores']['final']['active']:
            continue
        shard = (draw-design.DRAWS[0]) % design.SHARDS
        trial = final_admission(row)
        framed = trial['route'] == live.TAG and trial['start'] in framed_starts(trace['binding_events'])
        key = family, law, shard
        cohorts = tuple(label for label, enabled in (('active',True), ('framed',framed))
                        if enabled and selected[key,label] < 2)
        for label in cohorts:
            selected[key,label] += 1
        if cohorts:
            yield row, shard, ' '.join(cohorts)


def replay(item):
    row, shard, cohort = item
    family, law, draw = row['family'], row['law'], row['draw']
    arm = design.study.PRIMARY
    signed = row['arms'][arm]
    admission = final_admission(row)
    fits = {event['start']: event for event in signed['binding_events']}
    fit = fits.get(admission['start']) if admission['route'] == live.TAG else None
    versions, scout, evidence = defaultdict(list), defaultdict(list), []
    gather, sample = live.evidence.Trials.gather, live.evidence.Trials.sample
    start = None

    def record_scout(trials, actor, count, stage):
        nonlocal start
        if stage == 'group_stage_scout' and count == ordered.SCOUT:
            start = trials.world.spent
        receipts = gather(trials, actor, count, stage)
        if start is not None and stage in ('group_stage_scout','repeated_group_stage_fit'):
            scout[start].extend(live.histories(receipts))
        return receipts

    def record_query(trials, actor, stage):
        nonlocal start
        receipt = sample(trials, actor, stage)
        stages = ('live_framed_memory_query','live_ordered_binding_query','checked_group_binding_fit')
        if receipt is not None and start is not None and stage in stages:
            base = getattr(actor, 'base', None)
            if isinstance(base, (memory.Controller, event.OrderedPolicy, phase.reports.GroupedPolicy)):
                versions[start].append(actor)
            else:
                scout[start].extend(live.histories((receipt,)))
        if stage == 'observation_binding_return_screen':
            start = None
        return receipt

    with (support.capture_final(evidence), patch.object(live.evidence.Trials,'gather',record_scout),
          patch.object(live.evidence.Trials,'sample',record_query)):
        header, replayed = design.study.learner.collect(design, (family, law, draw), arm, design.study.NAMESPACE)
    if (json.loads(json.dumps(header)) != {key: value for key,value in row.items() if key != 'arms'}
            or json.loads(json.dumps(replayed)) != signed or len(evidence) != support.terminal.ASSESSMENTS):
        raise ValueError('support attribution requires the exact signed history and assessment count')
    measured = fit is not None
    candidates = versions[admission['start']] if measured else ()
    passive = scout[admission['start']] if measured else ()
    if measured:
        expected = (fit.get('framed_queries') or fit.get('ordered_queries') or phase.QUERIES * bool(fit['coherent']))
        if len(candidates) != expected:
            raise ValueError('require all realized deterministic query programs for the final admission')
    visits = Counter((word, words[index-1] if index else None, action)
                     for words, actions, _ in passive for index,(word,action) in enumerate(zip(words[:len(actions)],actions,strict=True))
                     if action != FALLBACK)
    floor = design.FAMILIES[family].baseline
    width = design.ceiling(family, law) - floor
    share = signed['scores']['final']['share']
    counts, gains, losses, local = Counter(), Counter(), Counter(), Counter()
    for trajectory, paid, _, verified, requests in evidence:
        if not verified:
            raise ValueError('the independent assessment must use authenticated ordinary episodes')
        status = support.support(trajectory, requests)
        value = (paid-floor) * share / (width*len(evidence))
        counts[status] += 1
        gains[status] += value
        losses[status] += paid < floor
        if measured and status == 'zero_propensity':
            matched = any(matches(candidate,trajectory,requests) for candidate in candidates)
            label = 'query_supported' if matched else 'still_unsupported'
            counts[label] += 1
            gains[label] += value
        if visits:
            word, previous = support.model.unwrap(trajectory.observation), None
            for (_, _, outcome), action in zip(trajectory.trace, requests, strict=True):
                if action != FALLBACK:
                    local[visits[word, previous, action]] += 1
                previous, word = word, support.model.unwrap(outcome.observation)
    total = sum(gains[status] for status in STATUSES)
    if not isclose(total, signed['scores']['final']['gain'], rel_tol=0, abs_tol=1e-12):
        raise ValueError('support attribution must reconstruct the signed final gain')
    source = (json.dumps(row,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()
    return dict(family=family, law=law, draw=draw, shard=shard, arm=arm, cohort=cohort, gain=total,
                assessments=len(evidence), queried_programs=len(candidates), observed_fit=measured, passive_resets=len(passive),
                local_requests=sum(local.values()) if measured else None, absent_local_requests=local[0] if measured else None,
                fit_after_change=admission['start'] >= row['switch'], source_sha256=sha256(source).hexdigest(),
                **{status:counts[status] for status in STATUSES}, **{status+'_gain':gains[status] for status in STATUSES},
                **{status+'_losses':losses[status] for status in STATUSES},
                **{status:counts[status] if measured else None for status in ('query_supported','still_unsupported')},
                **{status+'_gain':gains[status] if measured else None for status in ('query_supported','still_unsupported')})


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--verified-report', type=Path, required=True)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--workers', type=int, default=5)
    options = cli.parse_args()
    with ProcessPoolExecutor(max_workers=options.workers) as pool:
        write_csv(options.output, list(pool.map(replay, roster(options.verified_report))))
