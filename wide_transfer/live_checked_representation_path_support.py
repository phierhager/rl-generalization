"""Replay the logging support of final policies in the verified representation study."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from math import isclose
from pathlib import Path

from confirmatory.study import write_csv
from wide_transfer import approval_freshness_attribution as freshness
from wide_transfer import live_checked_representation_attribution as attribution
from wide_transfer import live_checked_representation_external as design
from wide_transfer import observation_refit_external_path_support as support


CATEGORIES = 'compatible', 'zero_propensity', 'early_retreat'


def nominated_route(row):
    trace = row['arms'][design.study.PRIMARY]
    nominations = {route: {event['start'] for event in trace['binding_events'] if event.get(field)}
                   for route, (_, field) in design.study.ROUTES.items()}
    return attribution.active_route(trace, row['clocks']['final'], trace['scores']['final']['active'], nominations)


def roster(directory):
    seen = Counter()
    for row in freshness.verified_rows(design, directory):
        family, law, draw = (row[key] for key in ('family', 'law', 'draw'))
        if law != design.NOMINATIONS[family]:
            continue
        route = nominated_route(row)
        shard = (draw - design.DRAWS[0]) % design.SHARDS
        if route == 'retreat':
            continue
        key = family, shard, route
        if seen[key] == 0:
            seen[key] += 1
            yield row, shard, route


def replay(item):
    row, shard, route = item
    family, law, draw = (row[key] for key in ('family', 'law', 'draw'))
    arm = design.study.PRIMARY
    signed = row['arms'][arm]
    evidence = []
    with support.capture_final(evidence):
        header, trace = design.study.learner.collect(design, (family, law, draw), arm, namespace=design.study.NAMESPACE)
    expected = {key: value for key, value in row.items() if key != 'arms'}
    if (json.loads(json.dumps(header)) != expected or json.loads(json.dumps(trace)) != signed
            or len(evidence) != support.terminal.ASSESSMENTS):
        raise ValueError('the final-assessment replay must reproduce the complete signed record')
    floor, ceiling = design.FAMILIES[family].baseline, design.ceiling(family, law)
    score = signed['scores']['final']
    width = (ceiling - floor)*len(evidence)
    counts, gains, losses = Counter(), Counter(), Counter()
    for trajectory, payout, _, verified, requests in evidence:
        if not verified:
            raise ValueError('support classification requires independently authenticated assessments')
        kind = support.support(trajectory, requests)
        counts[kind] += 1
        gains[kind] += score['share']*(payout-floor)/width
        losses[kind] += payout < floor
    if not isclose(sum(gains.values()), score['gain'], rel_tol=0., abs_tol=1e-12):
        raise ValueError('support categories must add to the authenticated gain')
    encoded = (json.dumps(row, sort_keys=True, separators=(',', ':'), allow_nan=False)+'\n').encode()
    return dict(family=family, law=law, draw=draw, shard=shard, route=route, arm=arm, gain=score['gain'],
                assessments=len(evidence), source_sha256=sha256(encoded).hexdigest(),
                **{kind: counts[kind] for kind in CATEGORIES},
                **{f'{kind}_gain': gains[kind] for kind in CATEGORIES},
                **{f'{kind}_losses': losses[kind] for kind in CATEGORIES})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verified-report', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, list(pool.map(replay, roster(args.verified_report))))
