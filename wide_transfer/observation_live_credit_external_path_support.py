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
from wide_transfer.panel import FALLBACK


CATEGORIES = 'zero_propensity', 'early_retreat', 'compatible'


def active_admission(row, arm):
    trace = row['arms'][arm]
    return max((trial for trial in trace['trials'] if trial['approval'] and trial['finish'] <= row['clocks']['final']),
               key=lambda trial: trial['finish'])


def credit_at_final(row):
    trace = row['arms'][design.study.PRIMARY]
    if not trace['scores']['final']['active']:
        return False
    current = active_admission(row, design.study.PRIMARY)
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
    scouts = {}
    arms = iter(design.ARMS)
    collect = live.collect
    gather = live.evidence.Trials.gather

    def capture_arm(*args, **kwargs):
        arm = next(arms)

        def capture_scout(trials, policy, count, stage):
            start = trials.world.spent
            outcomes = gather(trials, policy, count, stage)
            if stage == 'observation_binding_scout':
                scouts[arm, start] = live.histories(outcomes)
            return outcomes

        with support.capture_final(captured[arm]), patch.object(live.evidence.Trials, 'gather', capture_scout):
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
        approval = active_admission(row, arm)
        scout = scouts.get((arm, approval['start']))
        local_visits = Counter((word, words[age-1] if age else None, action)
                               for words, actions, _ in scout or ()
                               for age, (word, action) in enumerate(zip(words[:len(actions)], actions, strict=True))
                               if action != FALLBACK)
        local_counts = Counter()
        counts, gains = Counter(), Counter()
        for trajectory, payout, _, verified, requests in evidence:
            if not verified:
                raise ValueError('support attribution requires an authenticated assessment')
            status = support.support(trajectory, requests)
            counts[status] += 1
            gains[status] += (payout-floor) * score['share'] / (width * len(evidence))
            if local_visits:
                word, previous = support.model.unwrap(trajectory.observation), None
                for (_, _, outcome), action in zip(trajectory.trace, requests, strict=True):
                    if action != FALLBACK:
                        local_counts[local_visits[word, previous, action]] += 1
                    previous, word = word, support.model.unwrap(outcome.observation)
        if not isclose(sum(gains.values()), score['gain'], abs_tol=1e-12):
            raise ValueError('logging support components must reproduce the assessment gain')
        yield dict(family=family, law=law, draw=draw, shard=shard, arm=arm, cohort=' '.join(cohort),
                   assessments=len(evidence), gain=score['gain'], source_sha256=sha256(source).hexdigest(),
                   active_credit=arm == design.study.PRIMARY and credit_at_final(row),
                   matching_scout_resets=len(scout) if scout is not None else None,
                   local_actions=sum(local_counts.values()) if local_visits else None,
                   absent_local_actions=local_counts[0] if local_visits else None,
                   singleton_local_actions=local_counts[1] if local_visits else None,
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
