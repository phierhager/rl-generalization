"""Attribute held-out gain, availability and recovery to the actual release routes."""

import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
from statistics import median

from confirmatory.study import write_csv
from wide_transfer import checked_completion_stage_diagnostics as timing
from wide_transfer.clock_context_motion_external import FAMILIES, study


def diagnostics(group):
    initial, approvals = Counter(), Counter()
    active_routes = {clock: Counter() for clock in timing.PHASES}
    repair_delays, archive_delays = [], []
    pressure_alarms, model_alarms, early, archive_attempts = 0, 0, 0, 0
    for row, outcome in group:
        trials = outcome['trials']
        initial[trials[0]['route'] or 'unresolved'] += 1
        approvals.update(trial['route'] or 'unlabeled' for trial in trials if trial['approval'])
        edit = row['switch']
        final = row['clocks']['final']
        repair = next((trial for trial in trials if trial['start'] >= edit and trial['finish'] <= final
                       and trial['clock_motion_approval']), None)
        if repair:
            repair_delays.append(repair['finish'] - edit)
            early += repair['finish'] <= row['clocks']['early']
            if repair['clock_motion_reuse']:
                archive_delays.append(repair['finish'] - edit)
        archive_attempts += sum(trial['clock_motion_reuse'] for trial in trials)
        for at, cause in outcome['alarms']:
            if edit <= at <= final:
                pressure_alarms += cause in ('command_pair_pressure_loss', 'raw_loss', 'sequence_pressure_loss')
                model_alarms += cause == 'clock_context_motion_changed'
        for phase, counts in active_routes.items():
            if outcome['scores'][phase]['active']:
                cutoff = row['clocks'][phase]
                incumbent = next((trial for trial in reversed(trials) if trial['approval'] and trial['finish'] <= cutoff), None)
                if incumbent is None:
                    raise ValueError('an active clock needs a recorded approved proposal')
                counts[incumbent['route'] or 'unlabeled'] += 1
    return dict(initial_routes=json.dumps(initial, sort_keys=True), approved_routes=json.dumps(approvals, sort_keys=True),
                clock_motion_repairs=len(repair_delays), clock_motion_repairs_by_early=early,
                median_motion_repair=median(repair_delays) if repair_delays else None,
                retained_clock_motion=archive_attempts, median_archive_repair=median(archive_delays) if archive_delays else None,
                pressure_alarms=pressure_alarms, model_alarms=model_alarms,
                **{f'{phase}_routes': json.dumps(counts, sort_keys=True) for phase, counts in active_routes.items()})


def observations(source, *, protected=None, arms=study.ARMS, draws=study.DRAWS, conditions=28):
    if protected is None:
        protected = {family for family, spec in FAMILIES.items() if spec.qualified}
    groups, seen = defaultdict(list), set()
    for shard in sorted(source.glob('*.jsonl.gz')):
        with gzip.open(shard, 'rt', encoding='utf-8') as stream:
            for line in stream:
                row = json.loads(line)
                identity = row['family'], row['law'], row['draw']
                if identity in seen or set(row['arms']) != set(arms):
                    raise ValueError('need one authenticated four-arm row per registered identity')
                seen.add(identity)
                if row['family'] in protected:
                    for arm, outcome in row['arms'].items():
                        groups[(*identity[:2], arm)].append((row, outcome))
    if len(groups) != conditions * len(arms) or any(len(group) != len(draws) for group in groups.values()):
        raise ValueError('need the complete registered condition and arm roster')
    for (family, law, arm), group in sorted(groups.items()):
        snapshot = {f'{phase}_{metric}': value for phase in timing.PHASES
                    for metric, value in timing.snapshot(group, phase).items()}
        yield dict(family=family, law=law, arm=arm, draws=len(group), **snapshot, **diagnostics(group))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('verified_sources', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--randomized-live', action='store_true')
    args = parser.parse_args()
    settings = {}
    if args.randomized_live:
        from wide_transfer import randomized_motion_live_study as live
        settings = dict(protected=set(live.FAMILIES) - {live.REFUSAL}, arms=live.ARMS, draws=live.DRAWS,
                        conditions=len(live.matrix(1)) - len(live.LAWS[live.REFUSAL]))
    write_csv(args.output, list(observations(args.verified_sources, **settings)))
