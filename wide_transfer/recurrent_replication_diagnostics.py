"""Attribute recovery gaps and compare live and prior controllers in the sealed replication."""

import argparse
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

from confirmatory.study import write_csv
from wide_transfer import recurrent_replication_panel as design
from wide_transfer import recurrent_screen_study as study
from wide_transfer.monitored_stage_counts import verified_shard
from wide_transfer.recurrent_replication_evaluation import check_incumbent
from wide_transfer.recurrent_replication_study import matrix
from wide_transfer.recurrent_screen_diagnostics import contributions
from wide_transfer.recurrent_screen_evaluation import ARMS
from wide_transfer.triggered_audit_transfer import PHASES


def summarize(records, output):
    counts, gains, adaptation = Counter(), defaultdict(Counter), defaultdict(Counter)
    for row in records:
        family, law = row['family'], row['regime']
        reference, ceiling = row['baseline']['value'], row['ceiling']
        width = ceiling-reference
        for arm, (index, phase) in product(ARMS, enumerate(PHASES)):
            key = family, law, arm, phase
            record = row['arms'][arm]
            clock = row['clocks'][index]
            score = record['scores'][phase]
            counts[key] += 1
            gains[key].update(contributions(record, clock, phase, reference, ceiling))
            if design.NOMINATIONS.get(family) == law:
                incumbent = score['incumbent']
                adapted = score['stages']['after_change_approval']
                value = score['guarded']['value']
                prior_value = incumbent['value']
                adaptation[key].update(dict(
                    prior_available=int(incumbent['available']), replacement=int(incumbent['replaced']),
                    live=int(score['active']), after_change_approval=int(adapted),
                    prior_gain=incumbent['operation']*(prior_value-reference)/width,
                    live_gain=(score['offered_value']-reference)/width,
                    prior_unweighted=(prior_value-reference)/width,
                    live_unweighted=(value-reference)/width,
                    paired_gain=(value-prior_value)/width if incumbent['available'] else 0.,
                    available_without_new_approval=int(score['active'] and not adapted)))
    expected = {(family, law, arm, phase) for family, spec in design.FAMILIES.items() if spec.qualified
                for law, arm, phase in product(design.regimes(family), ARMS, PHASES)}
    if counts.keys() != expected or set(counts.values()) != {len(design.DRAWS)}:
        raise ValueError('the diagnostics need all original draws for every qualifying family and law')
    if adaptation.keys() != {key for key in expected if design.NOMINATIONS[key[0]] == key[1]}:
        raise ValueError('the prior-controller comparison must preserve every nominated edit')

    def rows(groups):
        for (family, law, arm, phase), fields in sorted(groups.items()):
            count = counts[family, law, arm, phase]
            yield dict(family=family, law=law, arm=arm, phase=phase, draws=count,
                       **{name: value/count for name, value in fields.items()})

    output.mkdir(exist_ok=True, parents=True)
    write_csv(output / 'recurrent-replication-gain-gap-attribution.csv', list(rows(gains)))
    write_csv(output / 'recurrent-replication-adaptation-attribution.csv', list(rows(adaptation)))


def original_records(source):
    seal = design.lock()
    roster = {(job['family'], job['shard']) for job in matrix(design)['include'] if design.FAMILIES[job['family']].qualified}
    shards = {f'{family}-{shard}.jsonl.gz': (family, shard) for family, shard in roster}
    paths = sorted(path for path in source.rglob('*.jsonl.gz') if path.name in shards)
    if len(paths) != len(shards) or {path.name for path in paths} != shards.keys():
        raise ValueError('supply each original qualifying source exactly once')
    for path in paths:
        family, shard = shards[path.name]
        _, records = verified_shard(path, seal)
        for identity, row in zip(study.roster(design, family, shard), records, strict=True):
            study.validate(design.PANEL, row, identity)
            if design.NOMINATIONS.get(family) == identity[1]:
                check_incumbent(row)
            yield row


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    options = parser.parse_args()
    summarize(original_records(options.source), options.output)
