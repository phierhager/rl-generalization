"""Trace the registered observation repair misses to their protected scout evidence."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from confirmatory.study import read_csv, read_json, write_csv
from wide_transfer import checked_additive_recipe as recipe
from wide_transfer import protected_additive_recipe_report as design
from wide_transfer.history_return_contrast_development import feedback, unwrap
from wide_transfer.live_action_memory_external_tasks import ENGRAVE, DepthEngraving


LAW = 'observation'


def measure(row):
    study = design.study
    draw = int(row['draw'])
    seed = f'{study.NAMESPACE}:{ENGRAVE}:{draw}'

    def scout(trials, capability):
        reference = study.design.reference(trials.world)
        commands = tuple(sorted(set(capability.allowed_commands) - {reference.fallback}))
        actor = study.fit.live.live.DeadlineController(feedback.Uniform(commands, reference.fallback, f'{seed}:fit-policy'))
        histories = tuple(study.fit.live.live.histories(trials.gather(actor, study.fit.SCOUT, 'shared_event_order_scout')))
        return histories, commands, reference.fallback

    (histories, commands, fallback), _ = study.fit.protected(study.design, ENGRAVE, LAW, f'{seed}:fit', study.fit.SCOUT, scout)
    digest = study.fit.original.encoding(histories)
    if digest != row['initial_sha256']:
        raise ValueError('the independent scout must reproduce its signed history')
    paths = []
    for words, actions, _ in histories:
        ordinary = actions[:-1] if actions and actions[-1] == fallback else actions
        paths.append(tuple((unwrap(word), action) for word, action in zip(words[:len(ordinary)], ordinary, strict=True)))
    quiet = Counter(word for path in paths[::2] for word, _ in path).most_common(1)[0][0]
    events = [tuple((word, action) for word, action in path if word != quiet) for path in paths]
    training_deltas = recipe.deltas(events[::2], 4, interior=True)
    wrap_witness = any(max(changes) - min(changes) == DepthEngraving.modulus for changes in training_deltas.values())
    chart = recipe.infer(paths, commands)
    expected = row['structure'] == study.MODE
    if bool(chart) != expected:
        raise ValueError('the same protected scout must produce the same chart decision')
    return dict(draw=draw, wrap_witness=wrap_witness, chart=expected, scout_sha256=digest,
                learned_modulus=chart.modulus if chart else None)


def roster(verified):
    receipt = read_json(verified / 'verification.json')
    study = design.study
    if receipt['registration'] != design.lock() or receipt['exact_replays'] != len(study.DRAWS) + 1:
        raise ValueError('require the complete independently verified recipe comparison')
    rows = [row for row in read_csv(verified / 'report' / 'arms.csv')
            if row['family'] == ENGRAVE and row['law'] == LAW and row['arm'] == study.RECIPE]
    if {int(row['draw']) for row in rows} != set(study.DRAWS) or len(rows) != len(study.DRAWS):
        raise ValueError('require a unique signed scout history for every registered observation draw')
    return rows


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--verified-report', type=Path, required=True)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--workers', type=int, default=4)
    options = cli.parse_args()
    with ProcessPoolExecutor(max_workers=options.workers) as pool:
        write_csv(options.output, list(pool.map(measure, roster(options.verified_report))))
