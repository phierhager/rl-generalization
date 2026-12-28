"""Measure repeated-scout trajectory support in authenticated held-out live assessments."""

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
from wide_transfer import live_report_group_external as design
from wide_transfer import observation_refit_external_path_support as support
from wide_transfer.live_report_group_development import live, collect
from wide_transfer.panel import FALLBACK


CATEGORIES = 'zero_propensity', 'early_retreat', 'compatible'


def roster(directory):
    seen = Counter()
    for row in freshness.verified_rows(design, directory):
        family, law, draw = (row[key] for key in ('family', 'law', 'draw'))
        if law != design.NOMINATIONS[family]:
            continue
        shard = (draw - design.DRAWS[0]) % design.SHARDS
        key = family, law, shard
        if seen[key] < 2 and row['arms'][design.study.PRIMARY]['scores']['final']['active']:
            seen[key] += 1
            yield row, shard


def replay(item):
    row, shard = item
    family, law, draw = (row[key] for key in ('family', 'law', 'draw'))
    arm = design.study.PRIMARY
    signed = row['arms'][arm]
    evidence, scouts = [], defaultdict(list)
    gather = live.evidence.Trials.gather
    current = None

    def record_scout(trials, actor, count, stage):
        nonlocal current
        start = trials.world.spent
        outcomes = gather(trials, actor, count, stage)
        if stage == 'group_stage_scout':
            current = start
            scouts[current].extend(live.histories(outcomes))
        if stage == 'repeated_group_stage_fit' and current is not None:
            scouts[current].extend(live.histories(outcomes))
            current = None
        return outcomes

    with support.capture_final(evidence), patch.object(live.evidence.Trials, 'gather', record_scout):
        header, trial = collect(design, (family, law, draw), arm, design.study.NAMESPACE)
    expected = {key: value for key, value in row.items() if key != 'arms'}
    if (json.loads(json.dumps(header)) != expected or json.loads(json.dumps(trial)) != signed
            or len(evidence) != support.terminal.ASSESSMENTS):
        raise ValueError('require the signed active policy record and all independent assessments')
    admission = max((trial for trial in signed['trials'] if trial['approval'] and trial['finish'] <= row['clocks']['final']),
                    key=lambda trial: trial['finish'])
    training = scouts.get(admission['start']) if admission['route'] == live.TAG else None
    visits = Counter((observation, words[time-1] if time else None, action)
                     for words, actions, _ in training or ()
                     for time, (observation, action) in enumerate(zip(words[:len(actions)], actions, strict=True))
                     if action != FALLBACK)
    floor = design.FAMILIES[family].baseline
    width = design.ceiling(family, law) - floor
    score = signed['scores']['final']
    counts, gains, losses, local = Counter(), Counter(), Counter(), Counter()
    for trajectory, payout, _, verified, requests in evidence:
        if not verified:
            raise ValueError('classify only authenticated ordinary executions')
        category = support.support(trajectory, requests)
        counts[category] += 1
        gains[category] += (payout-floor) * score['share'] / (width * len(evidence))
        losses[category] += payout < floor
        if visits:
            word, prior = support.model.unwrap(trajectory.observation), None
            for (_, _, outcome), action in zip(trajectory.trace, requests, strict=True):
                if action != FALLBACK:
                    local[visits[word, prior, action]] += 1
                prior, word = word, support.model.unwrap(outcome.observation)
    if not isclose(sum(gains.values()), score['gain'], abs_tol=1e-12):
        raise ValueError('each support category must reconstruct the signed gain')
    source = (json.dumps(row, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n').encode()
    return dict(family=family, law=law, draw=draw, shard=shard, arm=arm, gain=score['gain'],
                assessments=len(evidence), matching_scout_resets=len(training) if training is not None else None,
                local_requests=sum(local.values()) if visits else None, absent_local_requests=local[0] if visits else None,
                source_sha256=sha256(source).hexdigest(),
                **{category:counts[category] for category in CATEGORIES},
                **{category+'_gain':gains[category] for category in CATEGORIES},
                **{category+'_losses':losses[category] for category in CATEGORIES})


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--verified-report', type=Path, required=True)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--workers', type=int, default=6)
    args = cli.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, list(pool.map(replay, roster(args.verified_report))))
