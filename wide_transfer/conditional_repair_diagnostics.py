"""Measure matched-context evidence and interaction cost by decision time."""

import argparse
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

from confirmatory.study import write_csv
from wide_transfer import conditional_repair_panel as panel
from wide_transfer.conditional_repair import MIN_CONTEXT_TRIALS
from wide_transfer.conditional_repair_study import matrix
from wide_transfer.conditional_repair_transfer import ARMS, GUARD
from wide_transfer.monitored_composition_evaluation import live_at
from wide_transfer.monitored_stage_counts import verified_shard
from wide_transfer.scope_monitor_fault_diagnostics import summarize as fault_strata
from wide_transfer.scope_monitor_gain_diagnostics import varies


def summarize(source, output, stage_output=None):
    seal = panel.lock()
    expected = {f"{job['family']}-{job['shard']}.jsonl.gz" for job in matrix(panel)['include']}
    paths = sorted(source.rglob('*.jsonl.gz'))
    if len(paths) != len(expected) or {path.name for path in paths} != expected:
        raise ValueError('the diagnostics require the original qualification cohort')
    seen = set()
    groups = defaultdict(Counter)
    stages = defaultdict(Counter)
    for path in paths:
        _, rows = verified_shard(path, seal)
        for row in rows:
            family, law, draw = (row[key] for key in ('family', 'regime', 'draw'))
            identity = family, law, draw
            if identity in seen or draw not in panel.DRAWS:
                raise ValueError('a conditional repair diagnostic draw was unregistered or repeated')
            seen.add(identity)
            if stage_output is not None:
                clock = row['clocks'][-1]
                for arm, result in row['arms'].items():
                    if result['refused']:
                        continue
                    group = stages[family, law, arm]
                    lease = live_at(result['timeline'], clock)
                    group['draws'] += 1
                    group['live'] += lease is not None
                    group['live_context'] += lease is not None and varies(lease[0])
                    repair = result['repair']
                    finished = repair is not None and row['switch'] <= repair['start'] <= repair['finish'] <= clock
                    promoted = finished and repair['context']['promoted']
                    group['repairs'] += finished
                    group['promoted'] += promoted
                    group['promoted_screened_exact'] += promoted and repair['primary'] == repair['screened']
                    group['promoted_approved_exact'] += promoted and repair['approved'] and repair['primary'] == repair['candidate']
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
    if stage_output is not None:
        stage_output.parent.mkdir(parents=True, exist_ok=True)
        write_csv(stage_output, [dict(family=family, regime=law, arm=arm, **counts)
                                 for (family, law, arm), counts in sorted(stages.items())])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--stage-output', type=Path)
    parser.add_argument('--fault-output', type=Path)
    args = parser.parse_args()
    summarize(args.source, args.output, args.stage_output)
    if args.fault_output is not None:
        fault_strata(args.source, args.fault_output, panel, ARMS, GUARD)
