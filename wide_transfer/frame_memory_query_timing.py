"""Recover how early the verified frame-memory queries reached the payoff envelope."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean

from confirmatory.study import file_hash, read_csv, read_json, write_csv
from wide_transfer import protected_frame_memory_development as study
from wide_transfer import protected_frame_memory_report as registry
from wide_transfer.panel import REGIMES


def timing(row):
    family, law, draw = row['family'], row['law'], int(row['draw'])
    seed = f'{study.NAMESPACE}:{family}:{draw}'
    fit, charge = study.protected(study.design, family, law, f'{seed}:fit', study.SCOUT + study.QUERIES,
                                  lambda trials, cap: study.acquire(trials, cap, seed, study.COMPOSED))
    initial, followup, _, _, _, _, queries, structure, mode = fit
    encodings = {'initial_sha256': initial, 'followup_sha256': followup, 'query_sha256': queries}
    if (any(study.original.encoding(data) != row[key] for key, data in encodings.items())
            or charge != int(row['fit_charge']) or structure != row['structure'] or mode != row['mode']):
        raise ValueError('require an exact replay of the complete signed fitting history')
    floor = study.design.FAMILIES[family].baseline
    envelope = study.design.ceiling(family, law)-floor
    payouts = [(raw-floor)/envelope for _, _, raw in followup]
    return dict(family=family, law=law, draw=draw, arm=study.COMPOSED, fit_sha256=row['followup_sha256'],
                best_8=max(payouts[:8]), best_16=max(payouts),
                first_positive=next((i for i, value in enumerate(payouts,1) if value > 0), None),
                first_near_ceiling=next((i for i, value in enumerate(payouts,1) if value >= .98), None))


def authenticated(verified):
    proof = read_json(verified/'verification.json')
    expected = {study.ENGINEERING, *study.DRAWS}
    receipts = read_csv(verified/'verified-sources.csv')
    if (proof['registration'] != registry.lock() or proof['exact_replays'] != len(expected)
            or len(receipts) != len(expected) or {int(row['draw']) for row in receipts} != expected):
        raise ValueError('require every verified frame-memory development source')
    for receipt in receipts:
        draw = int(receipt['draw'])
        source = verified/'sources'/f'draw-{draw}.csv'
        if receipt['byte_exact'] != 'True' or file_hash(source) != receipt['csv_sha256']:
            raise ValueError('each source must match its authenticated receipt')
        if draw in study.DRAWS:
            for row in read_csv(source):
                if row['family'] in registry.TARGET and row['arm'] == study.COMPOSED and row['law'] in REGIMES:
                    yield row


def aggregate(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row['family'], row['law']].append(row)
    for (family, law), cohort in sorted(groups.items()):
        if len(cohort) != len(study.DRAWS):
            raise ValueError('each target requires the complete registered roster')
        yield dict(family=family, law=law, draws=len(cohort), best_8=mean(row['best_8'] for row in cohort),
                   best_16=mean(row['best_16'] for row in cohort),
                   near_ceiling_by_8=sum(row['best_8'] >= .98 for row in cohort),
                   near_ceiling_by_16=sum(row['best_16'] >= .98 for row in cohort),
                   positive_by_8=sum(row['best_8'] > 0 for row in cohort),
                   positive_by_16=sum(row['best_16'] > 0 for row in cohort))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--verified-report', type=Path, required=True)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--workers', type=int, default=4)
    args = cli.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        histories = list(pool.map(timing, authenticated(args.verified_report)))
    write_csv(args.output/'query-timing.csv', histories)
    write_csv(args.output/'query-timing-cells.csv', list(aggregate(histories)))
