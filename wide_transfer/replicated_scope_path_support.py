"""Replay protected assessments and measure departure from the source action law."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from csv import DictReader
from itertools import chain
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import file_hash, read_json, write_csv
from wide_transfer import local_scope_replicated_reading_support as design
from wide_transfer import live_local_scope_transfer_external_native as garnet
from wide_transfer.scope_monitor_tasks import KEEP
from wide_transfer.verify_local_scope_observation_support import row_hash


def decisions(episode, allowed):
    readings, commands, _ = episode
    for age, command in enumerate(commands):
        if command in allowed:
            yield (readings[age], readings[age - 1] if age else None), command


def unsupported_path(trajectory):
    seen = {}
    for context, action in trajectory:
        if seen.setdefault(context, action) != action:
            return True
    return False



def scored_native_choice(choice):
    (reading, _), _ = choice
    if not reading:
        return False
    _, turn = divmod((reading - 1) // garnet.STATES, garnet.TURNS)
    return turn < garnet.TURNS - 1


def replay(expected):
    family, law, draw = (expected[key] for key in ('family', 'law', 'draw'))
    original = design.prior.collect
    collected, assessments = [], []

    def record(task, regime, stream, count, actor):
        data, cost = original(task, regime, stream, count, actor)
        if stream.endswith(':fit'):
            collected.append(data)
        else:
            assessments.append(data)
        return data, cost

    with patch.object(design.prior, 'collect', record):
        observed = design.measure((family, law, draw))
    if (row_hash(observed) != row_hash(expected) or len(collected) != 1
            or len(assessments) != 2 * len(design.support.ARMS)):
        raise ValueError('path attribution must reproduce the authenticated comparison')
    training, commands, _ = collected[0]
    allowed = set(commands)
    observed_pairs = set(chain.from_iterable(decisions(episode, allowed) for episode in training))
    spec = design.support.design.TASKS[family]
    floor, span = spec.baseline, spec.ceiling - spec.baseline
    rows = []
    native = (family, law) == design.NATIVE
    for index, (episodes, available, _) in enumerate(assessments):
        if set(available) != allowed:
            raise ValueError('the fitted and assessed command interfaces must agree')
        scope = 'fixed' if index < len(design.support.ARMS) else 'replicated'
        method = design.support.ARMS[index % len(design.support.ARMS)]
        exact_paths, exact_gain, active, unseen, gained = 0, 0., 0, 0, 0.
        scored_paths, scored_gain = 0, 0.
        for episode in episodes:
            path = tuple(decisions(episode, allowed))
            gain = (episode[-1] - floor) / span
            gained += gain
            if unsupported_path(path):
                exact_paths += 1
                exact_gain += gain
            if native and unsupported_path(filter(scored_native_choice, path)):
                scored_paths += 1
                scored_gain += gain
            active += sum(action != KEEP for _, action in path)
            unseen += sum(action != KEEP and (context, action) not in observed_pairs for context, action in path)
        row = dict(family=family, law=law, draw=draw, support=scope, method=method,
                   episodes=len(episodes), gain=gained / len(episodes),
                   zero_propensity_paths=exact_paths, gain_on_zero_propensity_paths=exact_gain / len(episodes),
                   nonreference_actions=active, unseen_nonreference_choices=unseen, source_sha256=row_hash(expected))
        if native:
            row.update(zero_propensity_scored_paths=scored_paths,
                       gain_on_zero_propensity_scored_paths=scored_gain / len(episodes))
        rows.append(row)
    return rows


def roster(directory):
    receipt = read_json(directory / 'verification.json')
    if receipt['registration'] != design.support.seal() or receipt['draws'] != len(design.DRAWS) * len(design.CASES):
        raise ValueError('the path comparison requires the complete authenticated support study')
    with (directory / 'independent-replays.csv').open(encoding='utf-8', newline='') as stream:
        boundaries = {row['signed_sha256'] for row in DictReader(stream)
                      if row['byte_exact'] == 'True' and row['boundary'] in ('first', 'last')}
    with (directory / 'signed-sources.csv').open(encoding='utf-8', newline='') as stream:
        sources = list(DictReader(stream))
    items = []
    for source in sources:
        name = design.support.source_name(source['family'], source['law'], int(source['shard']))
        raw = directory / 'source' / name
        if file_hash(raw) != source['source_sha256']:
            raise ValueError('replay requires the authenticated source shard')
        group = design.support.receipt(raw)
        items.extend((group[0], group[-1]))
    if len(items) != len(boundaries) or {row_hash(row) for row in items} != boundaries:
        raise ValueError('include exactly the authenticated boundary identities')
    return items


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verified-report', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    with design.registration(), ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, list(chain.from_iterable(pool.map(replay, roster(args.verified_report)))))
