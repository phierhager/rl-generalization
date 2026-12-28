"""Measure the gain ceiling of retrospectively selecting a tested arm."""

import argparse
from collections import defaultdict
from csv import DictReader
from pathlib import Path

from confirmatory.study import file_hash, write_csv
from wide_transfer.protected_research_ledger import COMPACT_PANELS, compact_panel_rows


CLOCKS = 'sampled', 'final'
TARGETS = 80, 90


def measure(panel, cells, primary, metric, source):
    methods = {cell['arm']: cell for cell in cells}
    if len(cells) != len(methods) or primary not in methods:
        raise ValueError(f'{panel} needs a unique row for every registered comparison arm')
    bounds, estimate = {}, {}
    for arm, cell in methods.items():
        risk = cell[metric] and max(float(cell[metric]), float(cell['unconditional_upper'])) <= .05
        lower = {clock: float(cell[f'{clock}_lower']) for clock in CLOCKS}
        for target in TARGETS:
            for clock in CLOCKS:
                recorded = cell[f'{clock}_joint_{target}'] == 'True'
                if bool(risk and lower[clock] >= target / 100) != recorded:
                    raise ValueError(f'{panel} has a recorded joint gate inconsistent with its signed bounds')
        if risk:
            bounds[arm] = min(lower.values())
            estimate[arm] = min(float(cell[f'{clock}_gain']) for clock in CLOCKS)

    reference = methods[primary]
    best = max(bounds, key=lambda arm: (bounds[arm], arm == primary, arm), default=None)
    result = dict(panel=panel, family=reference['family'], law=reference['law'], source=source.name,
                  primary_arm=primary, number_of_arms=len(methods), exposed_arms=sum(bool(cell[metric]) for cell in cells),
                  harm_qualified_arms=len(bounds), primary_harm_pass=primary in bounds,
                  best_harm_qualified_arm=best, primary_lower=min(float(reference[f'{clock}_lower']) for clock in CLOCKS),
                  best_lower=bounds.get(best), best_point=max(estimate.values(), default=None))
    for target in TARGETS:
        result[f'primary_joint_{target}'] = primary in bounds and bounds[primary] >= target / 100
        result[f'any_arm_joint_{target}'] = best is not None and bounds[best] >= target / 100
        result[f'any_arm_each_clock_{target}'] = all(any(cell[f'{clock}_joint_{target}'] == 'True' for cell in cells)
                                                   for clock in CLOCKS)
    return result


def panel_observations(root, entry):
    panel, primary, metric, *_ = entry
    first, _ = compact_panel_rows(root, *entry)
    allowed = {(row['family'], row['regime']) for row in first}
    source = root / f'{panel}-cells.csv'
    groups = defaultdict(list)
    with source.open(newline='', encoding='utf-8') as stream:
        for cell in DictReader(stream):
            key = cell['family'], cell['law']
            if key in allowed:
                groups[key].append(cell)
    if set(groups) != allowed:
        raise ValueError(f'{panel} omitted a first-assessment condition')
    arm_sets = {frozenset(cell['arm'] for cell in group) for group in groups.values()}
    if len(arm_sets) != 1:
        raise ValueError(f'{panel} changed the comparison arms across conditions')
    digest = file_hash(source)
    return [dict(measure(panel, group, primary, metric, source), source_sha256=digest)
            for _, group in sorted(groups.items())]


def observations(root, through):
    rows = []
    for entry in COMPACT_PANELS:
        if len(entry) < 5 or not entry[4]:
            continue
        rows.extend(panel_observations(root, entry))
        if entry[0] == through:
            if len(rows) != len({(row['family'], row['law']) for row in rows}):
                raise ValueError('first assessments must be unique across studies')
            return rows
    raise ValueError(f'{through} has no comparable two-clock risk table')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--through', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    write_csv(args.output, observations(Path(__file__).resolve().parent, args.through))


if __name__ == '__main__':
    main()
