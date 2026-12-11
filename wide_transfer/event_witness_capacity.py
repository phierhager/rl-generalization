"""Measure executability of the fixed witness cue on completed event cohorts."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

from confirmatory.study import write_csv
from wide_transfer import event_timed_panel, shared_event_panel
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.event_timed_diagnostics import classify_marker
from wide_transfer.event_timed_repair import EVENT, MINIMUM_OCCURRENCES, compile_program
from wide_transfer.event_trial_allocation import mass
from wide_transfer.monitored_stage_counts import verified_shard
from wide_transfer.panel import FALLBACK


def compare(design, source, arm, marker, label):
    expected = {f'{family}-{index}.jsonl.gz' for family, count in design.SHARDS.items() for index in range(count)}
    paths = sorted(source.rglob('*.jsonl.gz'))
    if len(paths) != len(expected) or {path.name for path in paths} != expected:
        raise ValueError('use the full verified archives for the original event comparison')
    references = {family: DeadlineController(design.reference(SimpleNamespace(
        interface=SimpleNamespace(horizon=spec.horizon, fallback=FALLBACK))))
                  for family, spec in design.FAMILIES.items() if spec.qualified}
    identities = {(family, draw) for family in references for draw in design.DRAWS}
    counts = defaultdict(Counter)
    seal = design.lock()
    for path in paths:
        for row in verified_shard(path, seal)[1]:
            if row['regime'] != 'dynamics':
                continue
            family = row['family']
            identities.remove((family, row['draw']))
            repair = row['arms'][arm]['repair']
            if repair is None or not row['switch'] <= repair['start'] <= repair['finish'] <= row['clocks'][-1]:
                continue
            evidence = repair['event_evidence']
            if evidence is None:
                continue
            horizon = design.FAMILIES[family].horizon
            program = repair['scheduled'][0], (EVENT, *evidence['window'], *marker(family))
            policy = compile_program(references[family], program, horizon).base
            statuses = Counter(classify_marker(policy, prefix, horizon) for prefix in evidence['paths'])
            stats = counts[family]
            stats.update(statuses)
            stats['fits'] += 1
            stats['no_executable_path'] += statuses['eligible'] == 0
            stats['no_executable_path_with_repeat'] += statuses['eligible'] == 0 and statuses['repeat_veto'] > 0
            trials = len(evidence['log']) if 'log' in evidence else sum(map(len, evidence['branches']))
            rate = statuses['eligible'] / len(evidence['paths'])
            stats['direct_only_three_match_forecast_total'] += sum(
                mass(trials, hits, rate) for hits in range(MINIMUM_OCCURRENCES, trials + 1))
    if identities:
        raise ValueError('a registered dynamics evaluation is missing')
    return [dict(panel=label, family=family, **stats,
                 direct_only_three_match_forecast=stats['direct_only_three_match_forecast_total'] / stats['fits'])
            for family, stats in sorted(counts.items())]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--separate', required=True, type=Path)
    parser.add_argument('--shared', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    separate = compare(event_timed_panel, args.separate, 'event_timed_repair', lambda _: ('enter', 4), 'event-timed')
    shared = compare(shared_event_panel, args.shared, 'shared_event_log',
                     lambda family: ('enter', shared_event_panel.MECHANISMS[family].marker + 1), 'shared-event')
    write_csv(args.output, [*separate, *shared])
