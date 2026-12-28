"""Attribute signed live scout repairs to measured wrap evidence in each arm."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import approval_freshness_attribution as verification
from wide_transfer import checked_additive_recipe as chart
from wide_transfer import live_recipe_excitation_external as design
from wide_transfer import recipe_probe_excitation_development as probes
from wide_transfer.live_recipe_excitation_external_tasks import WRAPPED
from wide_transfer.panel import FALLBACK


def roster(verified):
    selected = Counter()
    for row in verification.verified_rows(design, verified):
        family, law, draw = (row[key] for key in ('family', 'law', 'draw'))
        if WRAPPED.get(family) != law:
            continue
        starts = {arm: min((event['start'] for event in trace['binding_events'] if event['start'] >= row['switch']), default=None)
                  for arm, trace in row['arms'].items()}
        shard = (draw - design.DRAWS[0]) % design.SHARDS
        if all(start is not None for start in starts.values()) and selected[family, shard] < 2:
            selected[family, shard] += 1
            for arm, start in starts.items():
                yield row, shard, arm, start


def witness(paths, idle, period, modulus):
    active = [tuple((word, action) for word, action in trajectory if word != idle) for trajectory in paths]
    effects = chart.deltas(active, period, interior=True)
    return any(max(values) - min(values) == modulus for values in effects.values())


def replay(item):
    signed, shard, arm, start = item
    family, law, draw = (signed[key] for key in ('family', 'law', 'draw'))
    service = design.study.learner.service
    trials_type = service.live.evidence.Trials
    gather = trials_type.gather
    measured, source = [], None

    def record(trials, actor, count, stage):
        nonlocal source
        if stage == 'group_stage_scout' and trials.world.spent == start:
            source = trials
        outcomes = gather(trials, actor, count, stage)
        if trials is source and stage == 'group_stage_scout':
            measured.extend(service.live.histories(outcomes[:probes.SCOUT - len(measured)]))
        return outcomes

    with patch.object(trials_type, 'gather', record):
        header, trace = design.study.learner.collect(design, (family, law, draw), arm, design.study.NAMESPACE)
    if (json.loads(json.dumps(header)) != {key: value for key, value in signed.items() if key != 'arms'}
            or json.loads(json.dumps(trace)) != signed['arms'][arm]):
        raise ValueError('the wrap audit must reproduce every field of the signed matched history')
    if len(measured) != probes.SCOUT:
        raise ValueError('each selected fit must replay its complete eight-scout acquisition')
    task = design.TASKS[family]
    paths = probes.reads(measured, FALLBACK)
    first_fold = paths[::2]
    idle = Counter(word for trajectory in first_fold for word, _ in trajectory).most_common(1)[0][0]
    fitted = chart.infer(paths, task.actions)
    events = [event for event in trace.get('recipe_excitation', ()) if event['start'] == start]
    wire = (json.dumps(signed, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n').encode()
    return dict(family=family, law=law, draw=draw, shard=shard, arm=arm, fit_start=start,
                first_two_fit_scouts_wrap=witness(first_fold[:2], idle, task.strokes, task.modulus),
                fitting_fold_wrap=witness(first_fold, idle, task.strokes, task.modulus),
                chart=bool(fitted), modulus=fitted.modulus if fitted else None,
                pilot_eligible=any(event['eligible'] for event in events), bursts=sum(event['bursts'] for event in events),
                source_sha256=sha256(wire).hexdigest())


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--verified-report', type=Path, required=True)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--workers', type=int, default=4)
    args = cli.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, list(pool.map(replay, roster(args.verified_report))))
