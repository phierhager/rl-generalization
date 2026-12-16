"""Locate the first goal-fit condition that fails on exactly reproduced original histories."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import checked_progress_live, checked_progress_panel as design, delayed_progress as progress
from wide_transfer.certified_feedback_switch_study import DRAWS
from wide_transfer.monitored_stage_counts import verified_shard


def analyze(trials, family):
    spec = design.FAMILIES[family]
    actions = design.FACTORIES[family].actions
    archive = list(progress.trajectories(trials, actions, spec.baseline))
    discovery, validation = archive[::2], archive[1::2]
    flags = [trace.gain > .05 for trace in discovery]
    goal, error = progress.fit_goal(discovery, validation)
    fields = options = 0
    if min(len(discovery), len(validation)) < progress.MIN_WRITES:
        result = 'insufficient completed trajectories'
    elif not any(flags) or all(flags):
        result = 'one payout class in discovery'
    else:
        directions = progress.persistent_directions(discovery)
        fields = np.count_nonzero(directions)
        outcomes = np.stack([trace.frames[-1] for trace in discovery]) * directions
        starts = np.quantile(np.stack([trace.frames[0] for trace in discovery]) * directions, .90, axis=0)
        thresholds = outcomes[flags].min(axis=0)
        options = np.count_nonzero((directions != 0) & (thresholds > starts + progress.EPSILON))
        if not options:
            result = 'no persistent field separates positive terminal from reset'
        elif goal is None:
            result = 'failed independent goal validation'
        else:
            result = 'goal fits both folds'
    return dict(trials=len(trials), trajectories=len(archive), discovery=len(discovery),
                positive_discovery=sum(flags), positive_validation=sum(trace.gain > .05 for trace in validation),
                persistent_fields=int(fields), eligible_fields=int(options), validation_error=error, outcome=result)


def worker(source, family, shard, output):
    path, = source.rglob(f'{family}-{shard}.jsonl.gz')
    draw = DRAWS[shard]
    original, = (row for row in verified_shard(path, design.lock())[1]
                 if row['draw'] == draw and row['regime'] == 'stationary')
    original_capture = checked_progress_live.capture_prefix
    captured = []

    def capture(environment, prefix):
        captured.append(prefix)
        return original_capture(environment, prefix)

    seed = f'{design.NAMESPACE}:{family}:{draw}'
    with patch.object(checked_progress_live, 'capture_prefix', capture):
        learned, _ = design.PANEL.learn(family, 'stationary', seed, original['switch'], True)
    if json.dumps(learned, sort_keys=True) != json.dumps(original['learner'], sort_keys=True):
        raise ValueError('access to the leading trajectory archive changed the original learner')
    if len(captured) != 1:
        raise ValueError('the registered path did not supply exactly one prefix')
    row = dict(family=family, draw=draw, exact_replay=True, initial_certificate=learned['initial'] is not None,
               **analyze(captured[0], family))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / f'{family}-{shard}.csv', [row])
    print(row)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--family', choices=tuple(design.WITNESSES), required=True)
    parser.add_argument('--shard', type=int, choices=(0, 1), required=True)
    parser.add_argument('--output', type=Path, required=True)
    worker(**vars(parser.parse_args()))
