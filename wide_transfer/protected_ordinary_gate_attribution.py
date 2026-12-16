"""Attribute ordinary first-assessment gate misses with a common operational scorer."""

import argparse
from pathlib import Path

from confirmatory.study import file_hash, read_csv, write_csv
from wide_transfer.panel import REGIMES
from wide_transfer.study import upper_binomial


PHASES = 'early', 'sampled', 'final'
REPORT_FIELDS = ('conditional_upper', 'unconditional_upper', 'raw_losses', 'exposed',
                 *(f'{phase}_{metric}' for phase in PHASES for metric in ('active', 'gain', 'lower')))
TAIL = .00005
RISK = .05


def matched_cells(ledger, root):
    sources = {}
    matched = []
    for entry in read_csv(ledger):
        source = root / entry['source']
        if source not in sources:
            digest = file_hash(source)
            cells = read_csv(source)
            common = set(REPORT_FIELDS).issubset(cells[0])
            index = {(cell['family'], cell['law'], cell['arm']): cell for cell in cells} if common else {}
            if common and len(index) != len(cells):
                raise ValueError(f'duplicate family, law or arm in {source}')
            sources[source] = digest, index
        digest, index = sources[source]
        if digest != entry['source_sha256']:
            raise ValueError(f'changed source report {source}')
        if not index:
            continue
        key = entry['family'], entry['regime'], entry['primary_arm']
        cell = index[key]
        exposure, losses = int(cell['exposed']), int(cell['raw_losses'])
        conditional = float(cell['conditional_upper']) if cell['conditional_upper'] else None
        if ((conditional is None) != (exposure == 0)
                or exposure and abs(conditional - upper_binomial(losses, exposure, TAIL)) > 1e-11):
            raise ValueError(f'{source} does not use the shared conditional harm test')
        draws = int(cell['draws'])
        if draws != int(entry['draws']) or not 0 <= losses <= exposure <= draws:
            raise ValueError(f'draw or event count mismatch in {source}')
        for phase in PHASES:
            active = int(cell[f'{phase}_active']) / draws
            if not 0. <= active <= 1. or float(cell[f'{phase}_gain']) > active + 1e-12:
                raise ValueError(f'{source} is incompatible with a unit improvement envelope')
        matched.append(dict(cell, study=entry['panel'], conditional=conditional,
                            safety=conditional is not None and max(conditional, float(cell['unconditional_upper'])) <= RISK))
    return matched


def summarize(rows, category, level):
    target = level / 100
    both_points = [min(float(row[f'{phase}_gain']) for phase in PHASES[1:]) >= target for row in rows]
    both_lowers = [min(float(row[f'{phase}_lower']) for phase in PHASES[1:]) >= target for row in rows]
    record = dict(
        law=category, target=level, cells=len(rows), studies=len({row['study'] for row in rows}),
        observed_conditional_losses=sum(int(row['raw_losses']) for row in rows),
        no_exposure=sum(int(row['exposed']) == 0 for row in rows),
        zero_losses_wide_bound=sum(int(row['raw_losses']) == 0 and row['conditional'] is not None
                                   and row['conditional'] > RISK for row in rows),
        losses_wide_bound=sum(int(row['raw_losses']) > 0 and row['conditional'] > RISK for row in rows),
        unconditional_fails=sum(float(row['unconditional_upper']) > RISK for row in rows),
        safety_passes=sum(row['safety'] for row in rows), both_late_point_passes=sum(both_points),
        both_late_lower_passes=sum(both_lowers),
        safety_and_both_late_lower_passes=sum(row['safety'] and passed for row, passed in zip(rows, both_lowers, strict=True)),
    )
    for phase in PHASES:
        entries = [(float(row[f'{phase}_gain']), int(row[f'{phase}_active']) / int(row['draws']))
                   for row in rows if row['safety']]
        record.update({
            f'{phase}_safe_point_misses': sum(gain < target for gain, _ in entries),
            f'{phase}_safe_availability_ceiling_misses': sum(active < target for _, active in entries),
            f'{phase}_safe_fill_every_inactive_misses': sum(gain + (1. - active) < target for gain, active in entries),
        })
    return record


def attribution(ledger, root):
    rows = matched_cells(ledger, root)
    if not rows:
        raise ValueError('no comparable first-assessment reports')
    return [summarize([row for row in rows if category == 'all' or row['law'] == category], category, level)
            for category in ('all', *REGIMES) for level in (80, 90)]


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--ledger', type=Path, required=True)
    cli.add_argument('--reports', type=Path, default=Path(__file__).resolve().parent)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    write_csv(args.output, attribution(args.ledger, args.reports))
