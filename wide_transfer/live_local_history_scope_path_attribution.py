"""Isolate the effect of the guard in already admitted wider controllers.

Take the first final local-reference release in each ordinary family, law,
and shard. Reproduce its enrolled trace, then assess the two guards with the
same fitted policy and a new shared assessment seed. This conditional sample
describes the fitted releases and leaves the registered service scores intact.
Path conflicts refer to the repeated scout that reuses a command whenever it
revisits the same public reading and previous command.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import approval_freshness_attribution as freshness
from wide_transfer import live_local_history_scope_study as design
from wide_transfer import observation_refit_external_path_support as support
from wide_transfer.panel import FALLBACK, REGIMES


terminal = support.terminal
learner = design.learner


def canonical(record):
    return (json.dumps(record, allow_nan=False, sort_keys=True, separators=(',', ':')) + '\n').encode()


def active_wider(row):
    trace = row['arms'][design.PRIMARY]
    if not trace['scores']['final']['active']:
        return False
    admission = max((trial for trial in trace['trials']
                     if trial['approval'] and trial['finish'] <= row['clocks']['final']),
                    key=lambda trial: trial['finish'])
    return any(event.get('wider_nomination') and event['start'] == admission['start']
               for event in trace['binding_events'])


def roster(directory):
    used = set()
    for row in freshness.verified_rows(design, directory):
        family, law, draw = (row[key] for key in ('family', 'law', 'draw'))
        shard = (draw - design.DRAWS[0]) % design.SHARDS
        group = family, law, shard
        if law in REGIMES and group not in used and active_wider(row):
            used.add(group)
            yield row, shard


def path_scope(trial, readings):
    reading, unfamiliar, resumed = trial.observation, False, False
    for remaining, command, outcome in trial.trace:
        if remaining == 1:
            break
        observed = learner.model.unwrap(reading) in readings
        unfamiliar |= not observed
        resumed |= unfamiliar and observed and command != FALLBACK
        reading = outcome.observation
    return unfamiliar, resumed


def before_unfamiliar(trial, readings):
    prefix = []
    reading = trial.observation
    for step in trial.trace:
        if learner.model.unwrap(reading) not in readings:
            break
        prefix.append(step)
        reading = step[2].observation
    return trial.observation, prefix


def fixed_assessment(task, law, seed, rules):
    reset, paths = terminal.authenticated_reset, []

    def record(*args):
        result = reset(*args)
        paths.append(result[0])
        return result

    with patch.object(terminal, 'authenticated_reset', record):
        score = terminal.score(task, law, seed, rules)
    if len(paths) != terminal.ASSESSMENTS or not score['valid']:
        raise ValueError('the fixed guard must run all independently authenticated assessments')
    return score, paths


@contextmanager
def capture(original_paths, direct):
    with support.capture_final(original_paths):
        summarize = terminal.summarize

        def evaluate(task, law, seed, history, change, clocks):
            final = terminal.live_at(history['timeline'], clocks['final'])
            scored = summarize(task, law, seed, history, change, clocks)
            ((tag, variant, (labels, weights, commands, local)), guard), = final
            if tag != learner.live.TAG or variant != learner.MODE or not local:
                raise ValueError('the final active policy must use the local-reference reading guard')
            direct['readings'] = frozenset(labels)
            global_guard = (((tag, variant, (labels, weights, commands, False)), guard),)
            stream = f'{seed}:independent-fixed-guard'
            direct['local'], local_paths = fixed_assessment(task, law, stream, final)
            direct['global'], global_paths = fixed_assessment(task, law, stream, global_guard)
            direct['fresh_common_prefixes'] = sum(
                before_unfamiliar(local_path, direct['readings']) == before_unfamiliar(global_path, direct['readings'])
                for local_path, global_path in zip(local_paths, global_paths, strict=True)
            )
            return scored

        with patch.object(terminal, 'summarize', evaluate):
            yield


def replay(item):
    row, shard = item
    family, law, draw = (row[key] for key in ('family', 'law', 'draw'))
    signed = row['arms'][design.PRIMARY]
    original_paths, direct = [], {}
    with capture(original_paths, direct):
        header, trace = learner.collect((family, law, draw), design.PRIMARY, design.NAMESPACE)
    expected = {key: value for key, value in row.items() if key != 'arms'}
    if (canonical(header) != canonical(expected) or canonical(trace) != canonical(signed)
            or len(original_paths) != terminal.ASSESSMENTS):
        raise ValueError('the guard diagnostic must reproduce the original signed history')
    baseline = design.FAMILIES[family].baseline
    scale = terminal.ASSESSMENTS * (design.ceiling(family, law) - baseline)
    share = signed['scores']['final']['share']
    unfamiliar = resumed = scout_conflicts = resumed_conflicts = 0
    gain, resumed_gain, scout_conflict_gain = 0., 0., 0.
    for trial, raw, _, valid, requests in original_paths:
        if not valid:
            raise ValueError('the signed path must have an authenticated assessment reset')
        attempted, reentered = path_scope(trial, direct['readings'])
        unfamiliar += attempted
        resumed += reentered
        contribution = share * (raw - baseline) / scale
        gain += contribution
        if reentered:
            resumed_gain += contribution
        if support.support(trial, requests) == 'zero_propensity':
            scout_conflicts += 1
            resumed_conflicts += reentered
            scout_conflict_gain += contribution
    if not isclose(gain, signed['scores']['final']['gain'], rel_tol=0., abs_tol=1.e-12):
        raise ValueError('scope-attributed gains must reconstruct the signed assessment')

    return dict(family=family, law=law, draw=draw, shard=shard, source_sha256=sha256(canonical(row)).hexdigest(),
                assessments=terminal.ASSESSMENTS, unfamiliar=unfamiliar, resumed=resumed,
                assessed_gain=gain, resumed_path_gain=resumed_gain, share=share,
                scout_conflicts=scout_conflicts, resumed_conflicts=resumed_conflicts,
                scout_conflict_gain=scout_conflict_gain,
                fresh_common_prefixes=direct['fresh_common_prefixes'],
                fresh_local_gain=direct['local']['gain'], fresh_global_gain=direct['global']['gain'],
                fresh_local_loss=direct['local']['raw_loss'], fresh_global_loss=direct['global']['raw_loss'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verified-report', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, list(pool.map(replay, roster(args.verified_report))))
