"""Measure exact logging support on signed held-out assessment paths."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from csv import DictReader
from hashlib import sha256
import gzip
from itertools import product
import json
from math import isclose
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import file_hash, read_json, write_csv
from wide_transfer import history_return_contrast_development as model
from wide_transfer import live_terminal_repair_study as terminal
from wide_transfer import observation_refit_transfer_external as design
from wide_transfer.panel import FALLBACK


def support(trial, requests):
    """Classify original command requests under the repeated fitting logger."""
    word, previous, used = model.unwrap(trial.observation), None, {}
    retreat = conflict = False
    for (remaining, _, outcome), action in zip(trial.trace, requests, strict=True):
        if remaining == 1:
            if action != FALLBACK:
                raise ValueError('the certified policy must respect the protected deadline')
            break
        if action == FALLBACK:
            retreat = True
            break
        key = word, previous
        if key in used and used[key] != action:
            conflict = True
        used[key] = action
        previous, word = word, model.unwrap(outcome.observation)
    if retreat:
        return 'early_retreat'
    return 'zero_propensity' if conflict else 'compatible'


@contextmanager
def capture_final(evidence):
    """Record complete protected final-assessment requests while retaining the original scorer."""
    summarize = terminal.summarize

    def capture_summary(task, condition, seed, history, change, clocks):
        final_rules = terminal.live_at(history['timeline'], clocks['final'])
        original_score = terminal.score

        def capture_score(scored_task, scored_law, scored_seed, rules):
            reset = terminal.authenticated_reset

            def capture_reset(native, checked, policy, mode, floor, score):
                choose, requests = policy.action, []

                def record(*args):
                    command = choose(*args)
                    requests.append(command)
                    return command

                with patch.object(policy, 'action', record):
                    result = reset(native, checked, policy, mode, floor, score)
                if len(requests) != len(result[0].trace):
                    raise ValueError('one authenticated request is needed per recorded step')
                evidence.append((*result, tuple(requests)))
                return result

            if rules == final_rules:
                with patch.object(terminal, 'authenticated_reset', capture_reset):
                    return original_score(scored_task, scored_law, scored_seed, rules)
            return original_score(scored_task, scored_law, scored_seed, rules)

        with patch.object(terminal, 'score', capture_score):
            return summarize(task, condition, seed, history, change, clocks)

    with patch.object(terminal, 'summarize', capture_summary):
        yield


def replay(line):
    row = json.loads(line)
    identity = row['family'], row['law'], row['draw']
    family, law, draw = identity
    result = []
    service_tag = design.study.development.live.live.TAG
    for arm in (design.study.PRIMARY, design.study.PAYOFF):
        signed = row['arms'][arm]
        if not signed['scores']['final']['active']:
            continue
        approval = max((trial for trial in signed['trials']
                        if trial['approval'] and trial['finish'] <= row['clocks']['final']),
                       key=lambda trial: trial['finish'])
        event = next((event for event in signed['binding_events'] if event['start'] == approval['start']), None)
        if (approval['route'] != service_tag or approval['start'] < row['switch'] or not event
                or event['mode'] != 'complete' or not event['accepted']):
            continue
        evidence = []
        with capture_final(evidence):
            header, trace = design.study.collect(design, identity, arm, design.study.NAMESPACE)
        if (json.loads(json.dumps(header)) != {key: value for key, value in row.items() if key != 'arms'}
                or json.loads(json.dumps(trace)) != signed or len(evidence) != terminal.ASSESSMENTS):
            raise ValueError('require the exact signed history with its full final assessment')
        floor = design.FAMILIES[family].baseline
        width = design.ceiling(family, law) - floor
        share = signed['scores']['final']['share']
        counts, gains, losses = Counter(), Counter(), Counter()
        for trial, payout, _, verified, requests in evidence:
            if not verified:
                raise ValueError('support attribution requires authenticated ordinary receipts')
            status = support(trial, requests)
            counts[status] += 1
            losses[status] += payout < floor
            gains[status] += (payout - floor) * share / (width * len(evidence))
        if not isclose(sum(gains.values()), signed['scores']['final']['gain'], abs_tol=1e-12):
            raise ValueError('trajectory-level components must reproduce the complete assessment')
        categories = ('zero_propensity', 'early_retreat', 'compatible')
        result.append(dict(family=family, law=law, draw=draw, arm=arm, source_sha256=sha256(line).hexdigest(),
                           assessments=len(evidence), gain=signed['scores']['final']['gain'],
                           **{status: counts[status] for status in categories},
                           **{f'gain_{status}': gains[status] for status in categories},
                           **{f'losses_{status}': losses[status] for status in categories}))
    return result


def selected_sources(directory, count):
    receipt = read_json(directory / 'verification.json')
    if (receipt['registration'] != design.lock() or receipt['byte_exact'] != receipt['histories']
            or receipt['shards'] != len(design.matrix())):
        raise ValueError('require the complete verified held-out run')
    with (directory / 'signed-sources.csv').open(encoding='utf-8', newline='') as file:
        sources = [row for row in DictReader(file) if row['task'] in design.PURE_READOUT and row['law'] == 'observation']
    indexed = {(row['task'], row['law'], int(row['shard'])): row for row in sources}
    expected = set(product(design.PURE_READOUT, ('observation',), range(design.study.SHARDS)))
    if len(sources) != len(expected) or indexed.keys() != expected:
        raise ValueError('both pure recodings must include every registered shard')
    for (family, law, shard), row in indexed.items():
        path = directory / 'source' / f'{family}-{law}-{shard}.jsonl.gz'
        if row['lock'] != receipt['registration'] or file_hash(path) != row['sha256']:
            raise ValueError('require the original authenticated shard')
        with gzip.open(path, 'rb') as stream:
            for _ in range(count):
                yield next(stream)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verified-report', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    args=parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for group in pool.map(replay, selected_sources(args.verified_report, 4)) for row in group])
