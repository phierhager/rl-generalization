"""Explain paired gain and recovery stages in the retained-event comparison."""

import argparse
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
from statistics import mean
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import persistent_event_feedback_development as study
from wide_transfer import recurrent_archive_gain_contrasts as paired
from wide_transfer.monitored_stage_counts import verified_shard
from wide_transfer.protected_prefix_study import roster


def summarize(rows, output, *, registry=study):
    counts = Counter()
    outcomes, delays, diffs = defaultdict(Counter), defaultdict(list), defaultdict(list)
    observed = set()
    for row in rows:
        family, law, draw = (row[key] for key in ('family', 'regime', 'draw'))
        identity = family, law, draw
        if identity in observed or not registry.PANEL.families[family].qualified:
            raise ValueError('every qualifying draw must appear exactly once')
        observed.add(identity)
        floor = row['baseline']['value']
        width = row['ceiling']-floor
        clocks = tuple(zip(registry.PHASES, (*row['clocks'], row['early_clock']), strict=True))
        for arm, (phase, time) in product(registry.ARMS, clocks):
            ledger = row['arms'][arm]
            score = ledger['scores'][phase]
            key = family, law, phase, arm
            alarms = [event['time'] for event in ledger['alarms'] if event['time'] <= time]
            post_edit = [moment-row['switch'] for moment in alarms if moment >= row['switch']]
            counts[key] += 1
            outcomes[key].update(active=score['active'], event_active=score['event_active'],
                groups_found=score['event_group_fits'] > 0, fitting_reached_support=score['event_supported_probes'] > 0,
                event_released=score['event_released'] > 0, event_repaired_active=score['event_repaired_active'],
                pre_edit_alarm=any(moment < row['switch'] for moment in alarms), post_edit_alarm=bool(post_edit),
                operational_loss=any(moment <= time for moment in ledger['live_losses']),
                offered_fraction=(score['offered_value']-floor)/width,
                raw_event_fraction=(score['guarded']['value']-floor)/width if score['event_active'] else 0.,
                raw_other_live_fraction=(score['guarded']['value']-floor)/width
                if score['active'] and not score['event_active'] else 0.)
            if post_edit:
                delays[key].append(min(post_edit))
        for (phase, _), control in product(clocks, registry.ARMS[:-1]):
            with patch.object(paired.development, 'ARMS', registry.ARMS):
                result = paired.contrast(row, control, phase)
            diffs[family, law, phase, control].append({name.replace('archive_only', 'retained_only'): value
                                                       for name, value in result.items()})
    expected = {(family, law, draw) for family, spec in registry.PANEL.families.items() if spec.qualified
                for law, draw in product(registry.regimes(family), registry.DRAWS)}
    if observed != expected or set(counts.values()) != {len(registry.DRAWS)}:
        raise ValueError('the stage diagnosis requires the complete matched cohort')
    cells = []
    for key, totals in sorted(outcomes.items()):
        family, law, phase, arm = key
        event, other = totals['event_active'], totals['active']-totals['event_active']
        measured = {name: value/counts[key] for name, value in totals.items()
                    if name not in ('raw_event_fraction', 'raw_other_live_fraction')}
        cells.append(dict(family=family, law=law, phase=phase, arm=arm, draws=counts[key], **measured,
                          mean_alarm_delay=mean(delays[key]) if delays[key] else None,
                          mean_raw_event_fraction=totals['raw_event_fraction']/event if event else None,
                          mean_raw_other_live_fraction=totals['raw_other_live_fraction']/other if other else None))
    matching = [dict(family=family, law=law, phase=phase, control=control, draws=len(group),
                     **{field: mean(sample[field] for sample in group) for field in group[0]})
                for (family, law, phase, control), group in sorted(diffs.items())]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output/'stages.csv', cells)
    write_csv(output/'paired-gains.csv', matching)


def signed_records(source, *, registry=study):
    signature = registry.lock()
    names = {f'{family}-{shard}.jsonl.gz': (family, shard)
             for family, spec in registry.PANEL.families.items() if spec.qualified
             for shard in range(registry.SHARDS[family])}
    paths = sorted(path for path in source.rglob('*.jsonl.gz') if path.name in names)
    if len(paths) != len(names) or {path.name for path in paths} != names.keys():
        raise ValueError('use the complete set of signed qualifying shards')
    for path in paths:
        _, rows = verified_shard(path, signature)
        family, index = names[path.name]
        for identity, row in zip(roster(registry, family, index), rows, strict=True):
            registry.validate(row, identity)
            yield row


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--portfolio', action='store_true')
    args = parser.parse_args()
    if args.portfolio:
        from wide_transfer import persistent_event_recovery_development as registry
    else:
        registry = study
    summarize(signed_records(args.source, registry=registry), args.output, registry=registry)
