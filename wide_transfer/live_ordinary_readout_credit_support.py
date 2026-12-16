"""Replay finite fitting support for independently assessed numeric policies."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import approval_freshness_attribution as verified
from wide_transfer import live_ordinary_readout_credit_external as design
from wide_transfer import observation_refit_external_path_support as assessments
from wide_transfer.panel import FALLBACK


def active_numeric(row, study):
    trace = row['arms'][study.PRIMARY]
    if trace.get('refused') or not trace['scores']['final']['active']:
        return None
    approval = max((trial for trial in trace['trials'] if trial['approval'] and trial['finish'] <= row['clocks']['final']),
                   key=lambda trial: trial['finish'])
    if approval['route'] == study.learner.live.TAG and any(event.get('numeric_nomination') and event['start'] == approval['start']
                                                         for event in trace['binding_events']):
        return approval
    return None


def roster(directory):
    selected = Counter()
    for row in verified.verified_rows(design, directory):
        family, law, draw = (row[key] for key in ('family', 'law', 'draw'))
        if design.NOMINATIONS.get(family) != law:
            continue
        approval = active_numeric(row, design.study)
        if approval is None:
            continue
        cohort = 'fresh' if approval['start'] >= row['switch'] else 'carried'
        shard = (draw - design.DRAWS[0]) % design.SHARDS
        if selected[family, shard, cohort] < 2:
            selected[family, shard, cohort] += 1
            yield row, shard, cohort


def replay(item, *, panel=design, namespace=None):
    signed, shard, cohort = item
    learner, arm = panel.study.learner, panel.study.PRIMARY
    family, law, draw = (signed[key] for key in ('family', 'law', 'draw'))
    admission = active_numeric(signed, panel.study)
    evidence, fitted = [], {}
    propose, layout = learner.Attempt.propose, learner.select_layout

    def capture(method, trials, reference, commands, seed):
        start = trials.world.spent

        def retain(histories, available, fallback):
            geometry = layout(histories, available, fallback)
            if geometry is not None and start == admission['start']:
                fitted[start] = histories, available
            return geometry

        with patch.object(learner, 'select_layout', retain):
            return propose(method, trials, reference, commands, seed)

    with assessments.capture_final(evidence), patch.object(learner.Attempt, 'propose', capture):
        header, trace = learner.collect(panel, (family, law, draw), arm, namespace or panel.study.NAMESPACE)
    if (json.loads(json.dumps(header)) != {key: value for key, value in signed.items() if key != 'arms'}
            or json.loads(json.dumps(trace)) != signed['arms'][arm] or len(evidence) != assessments.terminal.ASSESSMENTS):
        raise ValueError('support attribution must exactly replay the signed assessment and history')
    histories, allowed = fitted[admission['start']]
    logged = {(word, command) for words, commands, _ in histories
              for word, command in zip(words[:len(commands)], commands, strict=True) if command in allowed}
    floor, ceiling = panel.FAMILIES[family].baseline, panel.ceiling(family, law)
    counts, gains = Counter(), Counter()
    for episode, payout, _, authenticated, requests in evidence:
        if not authenticated:
            raise ValueError('classification requires each authenticated ordinary assessment')
        word = assessments.model.unwrap(episode.observation)
        missing, visits, early_retreat = 0, 0, False
        for (remaining, _, outcome), request in zip(episode.trace, requests, strict=True):
            if request in allowed:
                visits += 1
                missing += (word, request) not in logged
            elif request == FALLBACK and remaining > 1:
                early_retreat = True
            word = assessments.model.unwrap(outcome.observation)
        label = 'unseen_request' if missing else 'all_requests_seen'
        counts.update({label: 1, 'requests': visits, 'unseen_requests': missing, 'early_retreats': early_retreat})
        gains[label] += (payout - floor) * trace['scores']['final']['share'] / ((ceiling - floor) * len(evidence))
    if not isclose(sum(gains.values()), trace['scores']['final']['gain'], abs_tol=1e-12, rel_tol=0.):
        raise ValueError('the classified trajectories must reconstruct the complete assessment value')
    line = (json.dumps(signed, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n').encode()
    return dict(family=family, law=law, draw=draw, shard=shard, cohort=cohort, fit_resets=len(histories),
                fit_pairs=len(logged), assessments=len(evidence), requests=counts['requests'],
                unseen_requests=counts['unseen_requests'], paths_unseen=counts['unseen_request'],
                early_retreats=counts['early_retreats'], gain_on_unseen_paths=gains['unseen_request'],
                gain_all_paths=sum(gains.values()), source_sha256=sha256(line).hexdigest())


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--verified-report', type=Path, required=True)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--workers', type=int, default=4)
    args = cli.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, list(pool.map(replay, roster(args.verified_report))))
