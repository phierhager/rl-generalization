"""Measure matched-context evidence and interaction cost by decision time."""

import argparse
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

from confirmatory.study import write_csv
from wide_transfer import conditional_repair_panel as panel
from wide_transfer.conditional_repair import MIN_CONTEXT_TRIALS
from wide_transfer.conditional_repair_study import matrix
from wide_transfer.conditional_repair_transfer import ARMS
from wide_transfer.monitored_stage_counts import verified_shard


def summarize(source, output):
    seal = panel.lock()
    expected = {f"{job['family']}-{job['shard']}.jsonl.gz" for job in matrix(panel)['include']}
    paths = sorted(source.rglob('*.jsonl.gz'))
    if len(paths) != len(expected) or {path.name for path in paths} != expected:
        raise ValueError('the diagnostics require the original qualification cohort')
    seen = set()
    groups = defaultdict(Counter)
    for path in paths:
        _, rows = verified_shard(path, seal)
        for row in rows:
            family, law, draw = (row[key] for key in ('family', 'regime', 'draw'))
            identity = family, law, draw
            if identity in seen or draw not in panel.DRAWS:
                raise ValueError('a conditional repair diagnostic draw was unregistered or repeated')
            seen.add(identity)
            record = row['arms'][ARMS[1]]['repair'] if not row['arms'][ARMS[1]]['refused'] else None
            if not record or not row['switch'] <= record['start'] <= record['finish'] <= row['clocks'][-1]:
                continue
            context = record['context']
            for probe in context['probes']:
                group = groups[family, law, probe['age']]
                group['probed'] += 1
                group['attempts'] += probe['attempts']
                group['stopped'] += probe['stopped']
                group['matched_incumbent'] += probe['samples'][0]
                group['matched_challenger'] += probe['samples'][1]
                group['interactions'] += probe['interactions']
                group['enough_both'] += min(probe['samples']) >= MIN_CONTEXT_TRIALS
                group['supported'] += probe['supported']
                group['promoted'] += probe['supported'] and context['promoted']
                group['promoted_approved'] += probe['supported'] and context['promoted'] and record['approved']
    roster = {(family, law, draw) for family in panel.FAMILIES for law, draw in product(panel.regimes(family), panel.DRAWS)}
    if seen != roster:
        raise ValueError('the diagnostic roster did not match the qualification')
    output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(output, [dict(family=family, regime=law, age=age, **dict(values)) for (family, law, age), values in sorted(groups.items())])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    summarize(args.source, args.output)
