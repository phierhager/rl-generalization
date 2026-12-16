"""Replay final held-out policy paths against the frozen scout's whole-path support."""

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
from wide_transfer import observation_live_credit_transfer_external as design
from wide_transfer import observation_refit_external_path_support as support
from wide_transfer.observation_live_credit_development import live


CATEGORIES = 'zero_propensity', 'early_retreat', 'compatible'


def credit_at_final(row):
    trace = row['arms'][design.study.PRIMARY]
    if not trace['scores']['final']['active']:
        return False
    approvals = [trial for trial in trace['trials'] if trial['approval'] and trial['finish'] <= row['clocks']['final']]
    current = max(approvals, key=lambda trial: trial['finish'])
    return current['route'] == live.TAG and any(event['start'] == current['start'] and event['accepted']
                                               and event['mode'] == 'credit' for event in trace['binding_events'])


def roster(directory):
    picked = Counter()
    for row in freshness.verified_rows(design, directory):
        family, law, draw = row['family'], row['law'], row['draw']
        if law != design.NOMINATIONS[family]:
            continue
        shard = (draw-design.DRAWS[0]) % design.SHARDS
        kind = []
        key = family, law, shard
        if picked[key, 'first_active'] < 2 and row['arms'][design.study.PRIMARY]['scores']['final']['active']:
            kind.append('first_active')
        if picked[key, 'first_credit'] < 2 and credit_at_final(row):
            kind.append('first_credit')
        for label in kind:
            picked[key, label] += 1
        if kind:
            yield row, shard, tuple(kind)


def replay(item):
    row, shard, cohort = item
    identity = row['family'], row['law'], row['draw']
    family, law, draw = identity
    captured = defaultdict(list)
    arms = iter(design.ARMS)
    collect = live.collect

    def capture_arm(*args, **kwargs):
        arm = next(arms)
        with support.capture_final(captured[arm]):
            return collect(*args, **kwargs)

    with patch.object(live, 'collect', capture_arm):
        actual = design.compare(identity)
    if json.loads(json.dumps(actual)) != row:
        raise ValueError('trajectory capture must reproduce the complete registered outcome')
    floor = design.FAMILIES[family].baseline
    width = design.ceiling(family, law) - floor
    source = (json.dumps(row, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n').encode()
    for arm in design.ARMS:
        score = row['arms'][arm]['scores']['final']
        if not score['active']:
            continue
        evidence = captured[arm]
        if len(evidence) != support.terminal.ASSESSMENTS:
            raise ValueError('require every assessment rollout of the active final policy')
        counts, gains = Counter(), Counter()
        for trajectory, payout, _, verified, requests in evidence:
            if not verified:
                raise ValueError('support attribution requires an authenticated assessment')
            status = support.support(trajectory, requests)
            counts[status] += 1
            gains[status] += (payout-floor) * score['share'] / (width * len(evidence))
        if not isclose(sum(gains.values()), score['gain'], abs_tol=1e-12):
            raise ValueError('logging support components must reproduce the assessment gain')
        yield dict(family=family, law=law, draw=draw, shard=shard, arm=arm, cohort=' '.join(cohort),
                   assessments=len(evidence), gain=score['gain'], source_sha256=sha256(source).hexdigest(),
                   active_credit=arm == design.study.PRIMARY and credit_at_final(row),
                   **{name: counts[name] for name in CATEGORIES},
                   **{name+'_gain': gains[name] for name in CATEGORIES})


def evaluate(item):
    return list(replay(item))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--verified-report', type=Path, required=True)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--workers', type=int, default=4)
    args = cli.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for batch in pool.map(evaluate, roster(args.verified_report)) for row in batch])
