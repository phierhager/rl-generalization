"""Decompose candidate selection and oracle gaps in the registered cohort."""

import argparse
from itertools import product
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer import relevant_challenge_panel as panel
from wide_transfer.guarded_transfer import OPERATIONAL
from wide_transfer.monitored_composition_evaluation import live_at
from wide_transfer.monitored_stage_counts import verified_shard
from wide_transfer.relevant_challenge import ARMS, decide, repeated_commands
from wide_transfer.relevant_challenge_study import matrix
from wide_transfer.relevant_challenge_transfer import GUARD
from wide_transfer.scope_monitor_fault_diagnostics import summarize as fault_strata
from wide_transfer.scope_monitor_gain_diagnostics import varies

def summarize(source, report):
    seal = panel.lock()
    observations = defaultdict(Counter)
    parts = defaultdict(lambda: ([], [], [], [], []))
    seen = set()
    expected = {f"{job['family']}-{job['shard']}.jsonl.gz" for job in matrix(panel)['include']}
    paths = sorted(source.rglob('*.jsonl.gz'))
    if len(paths) != len(expected) or {path.name for path in paths} != expected:
        raise ValueError('the repair diagnostic requires the complete original cohort')
    for path in paths:
        _, rows = verified_shard(path, seal)
        for row in rows:
            family, law, draw = (row[key] for key in ('family', 'regime', 'draw'))
            if draw not in panel.DRAWS or (family, law, draw) in seen:
                raise ValueError('a repair diagnostic identity was unregistered or repeated')
            seen.add((family, law, draw))
            if not panel.FAMILIES[family].qualified:
                continue
            clock = row['clocks'][-1]
            for arm in ARMS:
                result = row['arms'][arm]
                lease = live_at(result['timeline'], clock)
                group = observations[family, law, arm]
                group['draws'] += 1
                group['live'] += lease is not None
                group['live_context'] += lease is not None and varies(lease[0])
                witness, baseline = row['witness']['value'], row['baseline']['value']
                guarded = result['scores']['final']['guarded']['value']
                decomposition = parts[family, law, arm]
                for segment, value in zip(decomposition, (row['ceiling'] - baseline, row['ceiling'] - witness,
                                                           (1. - OPERATIONAL) * (witness - baseline),
                                                           OPERATIONAL * (witness - baseline) if lease is None else 0.,
                                                           OPERATIONAL * (witness - guarded) if lease is not None else 0.), strict=True):
                    segment.append(value)
                repair = result['repair']
                finished = bool(repair and row['switch'] <= repair['start'] <= repair['finish'] <= clock)
                group['finished_repairs'] += finished
                if not finished:
                    continue
                screen = repair['screen']
                global_assay, secondary = screen['global_assay'], screen['secondary']
                primary = decide(screen, ARMS[1], baseline)
                alternative = decide(screen, ARMS[2], baseline)
                group['screen_extra'] += len(screen['bank']) > screen['base_options']
                group['global_support'] += bool(global_assay and global_assay['supported'])
                group['secondary_test'] += secondary is not None
                group['secondary_support'] += bool(secondary and secondary['result']['positive_effect_p'] <= .02)
                group['completed_selects_repeat'] += bool(repeated_commands(primary, screen['available']))
                group['scope_changed'] += primary != alternative
                group['scope_abstained'] += primary is not None and alternative is None
                group['certified'] += repair['approved']
                group['certified_feedback'] += repair['approved'] and varies(repair['candidate'])
                group['certified_extra'] += (repair['approved'] and len(screen['bank']) > screen['base_options']
                                             and repair['candidate'] == screen['bank'][-1]['plan'])

    roster = {(family, law, draw) for family in panel.FAMILIES
              for law, draw in product(panel.regimes(family), panel.DRAWS)}
    if seen != roster:
        raise ValueError('a repair diagnostic condition contained the wrong draws')
    stages, gains = [], []
    for key, values in sorted(observations.items()):
        family, law, arm = key
        stages.append(dict(family=family, regime=law, arm=arm, **values))
        ratio, headroom, mixing, unavailable, quality = map(mean, parts[key])
        gains.append(dict(family=family, regime=law, arm=arm,
                          beyond_witness=headroom / ratio, operational_mix=mixing / ratio,
                          unavailable=unavailable / ratio, active_quality=quality / ratio))
    report.mkdir(parents=True, exist_ok=True)
    write_csv(report / 'stages.csv', stages)
    write_csv(report / 'gain-gap.csv', gains)
    fault_strata(source, report / 'fault-strata.csv', panel, ARMS, GUARD)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    arguments = parser.parse_args()
    summarize(arguments.source, arguments.output)
