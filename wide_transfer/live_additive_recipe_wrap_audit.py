"""Replay the registered observation scouts that can identify sensor wraps."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import approval_freshness_attribution as verification
from wide_transfer import checked_additive_recipe as recipe
from wide_transfer import live_additive_recipe_external as design
from wide_transfer import protected_additive_recipe_development as development
from wide_transfer.history_return_contrast_development import unwrap
from wide_transfer.live_additive_recipe_external_tasks import BALANCE, FILTER, TASKS
from wide_transfer.live_frame_memory_development import live
from wide_transfer.panel import FALLBACK


def roster(verified):
    selected = Counter()
    for row in verification.verified_rows(design, verified):
        family, law, draw = row['family'], row['law'], row['draw']
        if family not in (BALANCE, FILTER) or law != 'observation':
            continue
        trace = row['arms'][design.study.PRIMARY]
        start = min((fit['start'] for fit in trace['binding_events'] if fit['start'] >= row['switch']), default=None)
        shard = (draw - design.DRAWS[0]) % design.SHARDS
        key = family, shard
        if start is not None and selected[key] < 2:
            selected[key] += 1
            yield row, start


def replay(item):
    row, start = item
    family, law, draw = row['family'], row['law'], row['draw']
    arm = design.study.PRIMARY
    measured = []
    gather = live.evidence.Trials.gather

    def capture(trials, actor, count, stage):
        keep = trials.world.spent == start and stage == 'group_stage_scout' and count == development.fit.SCOUT
        records = gather(trials, actor, count, stage)
        if keep:
            measured.extend(live.histories(records))
        return records

    with patch.object(live.evidence.Trials, 'gather', capture):
        header, trace = design.study.learner.collect(design, (family, law, draw), arm, design.study.NAMESPACE)
    if (json.loads(json.dumps(header)) != {key: value for key, value in row.items() if key != 'arms'}
            or json.loads(json.dumps(trace)) != row['arms'][arm] or len(measured) != development.fit.SCOUT):
        raise ValueError('the completed ordinary scout must match its independently signed live trace')

    paths = []
    for words, actions, _ in measured:
        ordinary = actions[:-1] if actions and actions[-1] == FALLBACK else actions
        paths.append(tuple((unwrap(word), action) for word, action in zip(words[:len(ordinary)], ordinary, strict=True)))
    task = TASKS[family]
    commands = tuple(task.actions)
    idle = Counter(word for path in paths[::2] for word, _ in path).most_common(1)[0][0]
    events = [tuple((word, action) for word, action in path if word != idle) for path in paths]
    deltas = recipe.deltas(events[::2], task.strokes, interior=True)
    wrapped = any(max(changes) - min(changes) == task.modulus for changes in deltas.values())
    chart = recipe.infer(paths, commands)
    source = (json.dumps(row, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n').encode()
    return dict(family=family, law=law, draw=draw, fit_start=start, wraps=wrapped, chart=bool(chart),
                learned_modulus=chart.modulus if chart else None, source_sha256=sha256(source).hexdigest())


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--verified-report', type=Path, required=True)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--workers', type=int, default=4)
    options = cli.parse_args()
    with ProcessPoolExecutor(max_workers=options.workers) as pool:
        write_csv(options.output, list(pool.map(replay, roster(options.verified_report))))
