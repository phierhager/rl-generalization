"""Summarize matching, approval, and remaining regret in the substitute cohort."""

import argparse
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer import recourse_substitute_panel as panel
from wide_transfer.guarded_transfer import OPERATIONAL
from wide_transfer.monitored_composition_evaluation import live_at
from wide_transfer.monitored_composition_transfer import TOTAL
from wide_transfer.monitored_stage_counts import verified_shard
from wide_transfer.recourse_substitute import ARMS, MINIMUM_MATCHES
from wide_transfer.recourse_substitute_study import matrix


def has_substitute(program):
    return program is not None and program[1] is not None and len(program[1]) == 4


def summarize(source, output):
    expected = {f"{job['family']}-{job['shard']}.jsonl.gz" for job in matrix(panel)['include']}
    files = sorted(source.rglob('*.jsonl.gz'))
    if len(files) != len(expected) or {path.name for path in files} != expected:
        raise ValueError('use all qualification archives from the registered substitute study')
    roster = {(family, law, draw) for family in panel.FAMILIES
              for law, draw in product(panel.regimes(family), panel.DRAWS)}
    groups = defaultdict(Counter)
    gaps = defaultdict(lambda: ([], [], [], [], []))
    seal = panel.lock()

    for path in files:
        _, outcomes = verified_shard(path, seal)
        for row in outcomes:
            family, law, draw = (row[key] for key in ('family', 'regime', 'draw'))
            roster.remove((family, law, draw))
            if not panel.FAMILIES[family].qualified:
                continue
            clock = row['clocks'][-1]
            reference, witness = row['baseline']['value'], row['witness']['value']
            for arm in ARMS:
                key = family, law, arm
                result = row['arms'][arm]
                stats = groups[key]
                lease = live_at(result['timeline'], clock)
                active_value = result['scores']['final']['guarded']['value']
                stats['draws'] += 1
                stats['active'] += lease is not None
                stats['live_substitute'] += lease is not None and has_substitute(lease[0])
                parts = (row['ceiling'] - reference, row['ceiling'] - witness,
                         (1. - OPERATIONAL) * (witness - reference),
                         OPERATIONAL * (witness - reference) if lease is None else 0.,
                         OPERATIONAL * (witness - active_value) if lease is not None else 0.)
                for trajectory, value in zip(gaps[key], parts, strict=True):
                    trajectory.append(value)

                repair = result['repair']
                alarms = result['alarms']
                without_attempt = repair is None and bool(alarms) and alarms[0]['time'] <= clock
                stats['alarm_without_attempt'] += without_attempt
                if without_attempt:
                    alarm = alarms[0]['time']
                    cap = panel.FAMILIES[family].horizon + 1
                    stats['no_attempt_return_alarm'] += alarms[0]['cause'] == 'return'
                    stats['no_attempt_with_400_equivalents_to_final'] += alarm + 400 * cap <= clock
                    stats['no_attempt_with_400_equivalents_to_sampled'] += alarm + 400 * cap <= row['clocks'][0]
                    stats['no_attempt_with_400_equivalents_to_total'] += alarm + 400 * cap <= TOTAL
                completed = bool(repair and row['switch'] <= repair['start'] <= repair['finish'] <= clock)
                stats['completed_repairs'] += completed
                if not completed:
                    continue
                stats['approved'] += repair['approved']
                evidence = repair['substitution']
                stats['targeted'] += evidence is not None
                if evidence is None:
                    continue
                sizes = list(map(len, evidence['returns']))
                stats['alternatives'] += len(sizes) - 1
                stats['attempted'] += sum(sizes) + evidence['rejected']
                stats['unmatched'] += evidence['rejected']
                stats['enough_any'] += sizes[0] >= MINIMUM_MATCHES and max(sizes[1:]) >= MINIMUM_MATCHES
                stats['enough_all'] += min(sizes) >= MINIMUM_MATCHES
                stats['supported'] += evidence['selected'] is not None
                floor = panel.enforced_floor(family, law)
                stats['passed_challenge'] += bool(evidence['challenged'] and min(evidence['challenged']) >= floor)
                stats['selected_substitute'] += has_substitute(repair['candidate'])
                stats['approved_substitute'] += repair['approved'] and has_substitute(repair['candidate'])

    if roster:
        raise ValueError('the substitute cohort did not match the registered draw roster')
    stages, gain_gaps = [], []
    for (family, law, arm), counts in sorted(groups.items()):
        stages.append(dict(family=family, regime=law, arm=arm, **counts))
        oracle, witness, assignment, absence, quality = map(mean, gaps[family, law, arm])
        gain_gaps.append(dict(family=family, regime=law, arm=arm, beyond_witness=witness / oracle,
                              random_assignment=assignment / oracle, availability_gap=absence / oracle,
                              active_quality_gap=quality / oracle))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / 'stages.csv', stages)
    write_csv(output / 'gain-gap.csv', gain_gaps)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    summarize(args.source, args.output)
