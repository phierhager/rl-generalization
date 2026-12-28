"""Attribute offered-gain limits using authenticated per-draw assessments."""

import argparse
from collections import defaultdict
from csv import DictReader
import gzip
import json
from math import isclose
from pathlib import Path
from statistics import mean

from confirmatory.study import file_hash, write_csv
from wide_transfer.guarded_transfer import OPERATIONAL
from wide_transfer.panel import REGIMES


CLOCKS = 'early', 'sampled', 'final'
REPLICATIONS = frozenset({'noisy_two_view_tomography'})


def read_groups(source, arm):
    groups, seen = defaultdict(list), set()
    for path in sorted(source.rglob('*.jsonl.gz')):
        with gzip.open(path, 'rt', encoding='utf-8') as stream:
            for line in stream:
                row = json.loads(line)
                family, law, draw = (row[key] for key in ('family', 'law', 'draw'))
                if (family, law, draw) in seen:
                    raise ValueError(f'duplicate paired assessment in {family} {law} {draw}')
                seen.add((family, law, draw))
                if law in REGIMES and family not in REPLICATIONS:
                    groups[family, law].append(row['arms'][arm])
    if not groups or any(len(assessments) != 512 for assessments in groups.values()):
        raise ValueError('enter verified full science shards with 512 draws per ordinary condition')
    if any({law for current, law in groups if current == family} != set(REGIMES) for family, _ in groups):
        raise ValueError('the analysis needs all five ordinary laws of every included family')
    return groups


def attribution(cases, clock):
    offers = [row['scores'][clock] for row in cases]
    for item in offers:
        gain, share = item['gain'], item['share']
        if not 0. <= share <= OPERATIONAL + 1e-12 or not -share / 3. - 1e-12 <= gain <= share + 1e-12:
            raise ValueError('the case leaves the recorded normalized deployment envelope')
        if not item['active'] and (gain or share):
            raise ValueError('an inactive decision cannot earn offered gain')
    expected = mean(item['gain'] for item in offers)
    active = sum(item['active'] for item in offers)
    availability = active / len(offers)
    current_assignment = mean(item['share'] for item in offers)
    active_raw = [item['gain'] / item['share'] for item in offers if item['share'] > 0.]
    fill_inactive = expected + OPERATIONAL * (1. - availability)
    return dict(offered=expected, active=availability, effective_assignment=current_assignment,
                observed_active_raw_gain=mean(active_raw) if active_raw else None,
                ceiling_improve_active_only=current_assignment, ceiling_replace_inactive_only=fill_inactive,
                active_only_shortfall=current_assignment < .80, inactive_only_shortfall=fill_inactive < .80)


def registered_cells(path, arm):
    with path.open(encoding='utf-8', newline='') as stream:
        rows = [row for row in DictReader(stream) if row['arm'] == arm and row['law'] in REGIMES
                and row['family'] not in REPLICATIONS]
    cells = {(row['family'], row['law']): row for row in rows}
    if not cells or len(cells) != len(rows):
        raise ValueError('each arm needs one registered row per ordinary condition')
    return cells


def report(registrations):
    for panel, arm, directory, summary in registrations:
        summary = Path(summary)
        cells = registered_cells(summary, arm)
        groups = read_groups(Path(directory), arm)
        if set(cells) != set(groups):
            raise ValueError('verified sources must cover every registered ordinary condition')
        digest = file_hash(summary)
        for (family, law), cases in sorted(groups.items()):
            cell = cells[family, law]
            fitted = [trial for case in cases for trial in case['trials']]
            common = dict(panel=panel, family=family, law=law, arm=arm, draws=len(cases),
                          official_cells_sha256=digest,
                          initial_releases=sum(case['initial'] is not None for case in cases),
                          fresh_certificates=sum(case['recertified'] for case in cases),
                          first_alarms=sum(case['alarm'] is not None for case in cases),
                          proposal_missing=sum(trial['status'] == 'proposal_missing' for trial in fitted),
                          gain_unresolved=sum(trial['status'] == 'gain_unresolved' for trial in fitted))
            for clock in CLOCKS:
                diagnostic = attribution(cases, clock)
                if (int(cell['draws']) != len(cases)
                    or int(cell[f'{clock}_active']) != sum(case['scores'][clock]['active'] for case in cases)
                    or not isclose(float(cell[f'{clock}_gain']), diagnostic['offered'], abs_tol=1e-12)):
                    raise ValueError(f'case scores disagree with the report in {family} {law} {clock}')
                yield dict(common, clock=clock, **diagnostic)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', nargs=4, action='append', required=True,
                        metavar=('PANEL', 'ARM', 'VERIFIED_SOURCES', 'OFFICIAL_CELLS'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    write_csv(args.output, list(report(args.input)))


if __name__ == '__main__':
    main()
