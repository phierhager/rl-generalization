"""Attribute gain gaps using the registered learner's independently assessed checkpoints."""

import argparse
from collections import Counter, defaultdict
from itertools import product
from math import isclose
from pathlib import Path

from confirmatory.study import write_csv
from wide_transfer import recurrent_screen_panel as design, recurrent_screen_study as study
from wide_transfer.monitored_stage_counts import verified_shard
from wide_transfer.recurrent_screen_evaluation import ARMS
from wide_transfer.triggered_audit_transfer import PHASES


def contributions(record, clock, phase, reference, ceiling):
    score = record['scores'][phase]
    active, operation = score['active'], score['operation']
    span = ceiling-reference
    stages = score['stages']
    unreleased = float(not active and stages['first_launch'] is None)
    withdrawn = float(not active and stages['first_launch'] is not None)
    allocation = active*(1.-operation)
    quality = operation*(ceiling-score['guarded']['value'])/span
    achieved = (score['offered_value']-reference)/span
    if not isclose(unreleased+withdrawn+allocation+quality+achieved, 1., rel_tol=0., abs_tol=1e-12):
        raise ValueError('release, withdrawal, assignment and quality must explain the whole gain gap')
    return dict(unreleased_loss=unreleased, withdrawn_loss=withdrawn, operation_loss=allocation,
                controller_loss=quality, offered_fraction=achieved, available=float(active),
                active_candidate_gain=active*(score['guarded']['value']-reference),
                alarm_before_clock=float(any(event['time'] <= clock for event in record['alarms'])),
                any_operational_loss=float(any(time <= clock for time in record['live_losses'])),
                post_change_approval=float(stages['after_change_approval']))


def write_report(records, output):
    totals, counts = defaultdict(Counter), Counter()
    for row in records:
        if not design.FAMILIES[row['family']].qualified:
            raise ValueError('gain attribution requires a qualifying family')
        for arm, (phase_index, phase) in product(ARMS, enumerate(PHASES)):
            key = row['family'], row['regime'], arm, phase
            counts[key] += 1
            totals[key].update(contributions(row['arms'][arm], row['clocks'][phase_index], phase,
                                             row['baseline']['value'], row['ceiling']))
    expected = {(family, law, arm, clock) for family, spec in design.FAMILIES.items() if spec.qualified
                for law, arm, clock in product(design.regimes(family), ARMS, PHASES)}
    if set(counts) != expected or set(counts.values()) != {len(study.DRAWS)}:
        raise ValueError('gain attribution requires the full qualifying draw roster in every condition')
    cells = []
    for (family, law, arm, phase), counter in sorted(totals.items()):
        draws = counts[family, law, arm, phase]
        cells.append(dict(family=family, law=law, arm=arm, phase=phase, draws=draws,
                          **{name: value/draws for name, value in counter.items()}))
    write_csv(output, cells)


def original_records(source):
    seal = design.lock()
    names = {f'{family}-{index}.jsonl.gz': (family, index) for family, spec in design.FAMILIES.items() if spec.qualified
             for index in range(design.SHARDS[family])}
    paths = [path for path in source.rglob('*.jsonl.gz') if path.name in names]
    if len(paths) != len(names) or {path.name for path in paths} != set(names):
        raise ValueError('use each original qualification shard once')
    for path in sorted(paths, key=lambda item: item.name):
        family, index = names[path.name]
        _, rows = verified_shard(path, seal)
        for identity, row in zip(study.roster(design, family, index), rows, strict=True):
            study.validate(design.PANEL, row, identity)
            yield row


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    write_report(original_records(args.source), args.output)
