"""Attribute qualified snapshot gain shortfalls across shared-risk external studies."""

import argparse
from collections import defaultdict
from csv import DictReader
from pathlib import Path

from confirmatory.study import file_hash, write_csv
from wide_transfer.protected_research_ledger import COMPACT_PANELS, compact_panel_rows


PHASES = 'early', 'sampled', 'final'


def measure(study, cell, phase, source):
    draws = int(cell['draws'])
    active = int(cell[f'{phase}_active'])
    gain, lower = (float(cell[f'{phase}_{field}']) for field in ('gain', 'lower'))
    if not 0 <= active <= draws or gain > active / draws + 1e-12 or active == 0 and gain != 0.:
        raise ValueError(f'{study} gain and availability are incompatible at {phase}')
    availability = active / draws
    active_gain = gain / availability if active else None
    conditional = float(cell['conditional_upper']) if cell['conditional_upper'] else None
    unconditional = float(cell['unconditional_upper'])
    harm = conditional is not None and max(conditional, unconditional) <= .05
    return dict(panel=study, family=cell['family'], law=cell['law'], arm=cell['arm'], phase=phase,
                source=source[0], source_sha256=source[1], draws=draws, active=active, availability=availability,
                gain=gain, gain_lower=lower, gain_when_active=active_gain,
                conditional_upper=conditional, unconditional_upper=unconditional, harm_pass=harm,
                gain_under_perfect_missing=gain + 1 - availability,
                gap_from_absence=1 - availability, gap_on_active=availability - gain,
                cannot_reach_80_with_perfect_missing=gain + 1 - availability < .80 - 1e-12,
                cannot_reach_80_with_perfect_active=availability < .80 - 1e-12,
                cannot_reach_80_with_full_availability_same_quality=active_gain < .80 - 1e-12 if active else None)


def observations(root):
    seen = set()
    for entry in COMPACT_PANELS:
        if len(entry) < 5 or not entry[4]:
            continue
        study, arm, *_ = entry
        first, _ = compact_panel_rows(root, *entry)
        permitted = {(item['family'], item['regime']) for item in first}
        path = root / f'{study}-cells.csv'
        source = path.name, file_hash(path)
        with path.open(newline='', encoding='utf-8') as stream:
            for cell in DictReader(stream):
                identity = cell['family'], cell['law']
                if cell['arm'] != arm or identity not in permitted:
                    continue
                if identity in seen:
                    raise ValueError('an assessment family and law appeared more than once')
                seen.add(identity)
                yield from (measure(study, cell, phase, source) for phase in PHASES)


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row['phase']].append(row)
    for phase in PHASES:
        group = groups[phase]
        misses = [row for row in group if row['gain'] < .80 - 1e-12]
        supported = [row for row in misses if row['availability'] > 0.]
        unsafe = [row for row in misses if not row['harm_pass']]
        safe = [row for row in misses if row['harm_pass']]
        print(phase, dict(conditions=len(group), studies=len({row['panel'] for row in group}),
                          families=len({row['family'] for row in group}), point_misses=len(misses),
                          no_active=len(misses)-len(supported), harm_bounds_missed=len(unsafe),
                          missing_perfect_still_misses=sum(row['cannot_reach_80_with_perfect_missing'] for row in misses),
                          active_perfect_still_misses=sum(row['cannot_reach_80_with_perfect_active'] for row in misses),
                          active_and_missing_individually_insufficient=sum(row['cannot_reach_80_with_perfect_missing']
                                                                         and row['cannot_reach_80_with_perfect_active']
                                                                         for row in misses),
                          active_quality_below_80=sum(row['cannot_reach_80_with_full_availability_same_quality']
                                                      for row in supported),
                          safe_point_misses=len(safe),
                          safe_missing_perfect_still_misses=sum(row['cannot_reach_80_with_perfect_missing'] for row in safe),
                          safe_active_perfect_still_misses=sum(row['cannot_reach_80_with_perfect_active'] for row in safe),
                          gain_lower_only=sum(row['gain'] >= .80 and row['gain_lower'] < .80 for row in group)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    rows = list(observations(Path(__file__).resolve().parent))
    write_csv(args.output, rows)
    summarize(rows)


if __name__ == '__main__':
    main()
