"""Measure whether retained low-gain live policies receive fresh candidate fits."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from importlib import import_module
from math import isclose
from pathlib import Path
from statistics import mean
from typing import NamedTuple

from confirmatory.study import file_hash, read_csv, read_json, write_csv
from wide_transfer import approval_freshness_attribution as freshness
from wide_transfer.panel import REGIMES


DESIGNS = ('live_local_scope_transfer_external', 'live_replicated_scope_transfer_external',
           'live_action_history_scope_transfer_external', 'live_checked_state_scope_transfer_external')
REPLICATION = 'native_blackjack_clipped_risk_control'
RETAINED = 'carried_checked', 'carried_unchecked'
TARGET = .8
CHECKS = 3


class History(NamedTuple):
    stage: str
    fresh: bool
    gain: float
    quality: float | None
    estimate: float | None


def early_proxy(row, trace, floor):
    early = row['clocks']['early']
    before = [trial['finish'] for trial in trace['trials'] if trial['approval'] and trial['finish'] <= early]
    if not before or not trace['scores']['early']['active']:
        return None
    active = max(before)
    receipts = [payout for start, finish, _, _, payout, _, valid in trace['sequence_renewals']
                if active <= start <= finish <= early and valid]
    if len(receipts) < CHECKS:
        return None
    return (mean(receipts[-CHECKS:]) - floor) / (1. - floor)


def summarize(source):
    name, directory = source
    design = import_module(f'wide_transfer.{name}')
    primary = design.study.PRIMARY
    receipt = read_json(directory / 'verification.json')
    source_hash = file_hash(directory / 'report' / 'cells.csv')
    reference = {(row['family'], row['law']): row for row in read_csv(directory / 'report' / 'cells.csv')
                 if row['law'] in REGIMES and row['law'] != 'stationary' and row['family'] != REPLICATION
                 and row['arm'] == primary}
    groups = defaultdict(list)
    for row in freshness.verified_rows(design, directory):
        family, law = row['family'], row['law']
        if (family, law) not in reference:
            continue
        trace = row['arms'][primary]
        score = trace['scores']['final']
        floor = design.FAMILIES[family].baseline
        stage = freshness.stages(row, trace, floor, 'final')
        clock = row['clocks']['final']
        fresh = any(row['switch'] <= trial['start'] < clock and trial['fit_charge'] > 0 for trial in trace['trials'])
        share = score['share']
        potential = score['gain'] / share if score['active'] and share > 0. else None
        if not 0. <= share <= 1. or potential is not None and not -1.e-12 <= potential <= 1. + 1.e-12:
            raise ValueError('the normalized gain must respect the measured operating assignment')
        estimate = early_proxy(row, trace, floor) if stage == 'carried_checked' and potential is not None else None
        groups[family, law].append(History(stage, fresh, score['gain'], potential, estimate))
    if set(groups) != set(reference):
        raise ValueError('require the complete edited first-assessment roster')
    cells = []
    for (family, law), histories in sorted(groups.items()):
        signed = reference[family, law]
        size = len(histories)
        active = sum(item.stage != 'fallback' for item in histories)
        gain = mean(item.gain for item in histories)
        if (size != int(signed['draws']) or active != int(signed['final_active'])
                or not isclose(gain, float(signed['final_gain']), abs_tol=1.e-12, rel_tol=0.)):
            raise ValueError('the analysis must reconstruct hosted gain and activity')
        retained = [item for item in histories if item.stage in RETAINED]
        renewed_low = [item for item in retained if item.stage == 'carried_checked' and item.quality is not None
                       and item.quality < TARGET]
        no_fresh = [item for item in renewed_low if not item.fresh]
        proxy = [item for item in retained if item.estimate is not None]
        cells.append(dict(study=design.BASE, family=family, law=law, draws=size, final_gain=gain,
                          final_active=active, fresh_fit=sum(item.fresh for item in histories),
                          retained=len(retained), retained_no_fresh_fit=sum(not item.fresh for item in retained),
                          retained_current_checked=sum(item.stage == 'carried_checked' for item in retained),
                          retained_current_checked_below_80=len(renewed_low),
                          retained_current_checked_below_80_no_fresh_fit=len(no_fresh),
                          full_assignment_gap_no_fresh_fit=sum(TARGET - item.quality for item in no_fresh) / size,
                          proxy_draws=len(proxy), proxy_targets=sum(item.quality < TARGET for item in proxy),
                          proxy_flags=sum(item.estimate < TARGET for item in proxy),
                          proxy_correct_flags=sum(max(item.quality, item.estimate) < TARGET for item in proxy),
                          proxy_error_sum=sum(abs(item.quality - item.estimate) for item in proxy),
                          report=receipt['report'], report_sha256=receipt['report_sha256'], cells_sha256=source_hash))
    return cells


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verified', action='append', nargs=2, required=True, metavar=('DESIGN', 'DIRECTORY'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    paths = {design: Path(path) for design, path in args.verified}
    if len(args.verified) != len(DESIGNS) or set(paths) != set(DESIGNS):
        parser.error('provide the four fixed independently verified designs')
    with ProcessPoolExecutor(max_workers=len(DESIGNS)) as pool:
        results = [row for cells in pool.map(summarize, sorted(paths.items())) for row in cells]
    write_csv(args.output, results)


if __name__ == '__main__':
    main()
