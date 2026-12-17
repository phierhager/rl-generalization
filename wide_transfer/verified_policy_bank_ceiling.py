"""Bound what perfect routing among already tested policies could offer."""

import argparse
from collections import defaultdict
from importlib import import_module
from math import isclose
from pathlib import Path
from statistics import mean

from confirmatory.study import read_csv, read_json, write_csv, write_json
from online_split_audit import lower_mean
from wide_transfer import approval_freshness_attribution as verified
from wide_transfer.panel import REGIMES
from wide_transfer.verified_service_gain_limits import ERROR, PANELS, TARGETS, ceiling_points


COHORT = (*PANELS, 'live_report_group_external', 'live_numeric_archive_screen_external')
PHASES = verified.PHASES


def scores_at_clock(arms, ordered, phase, cap):
    scores = tuple(arms[arm]['scores'][phase] for arm in ordered)
    realized = tuple(score['gain'] for score in scores)
    active = tuple(score['active'] for score in scores)
    full = [0.]
    for score in scores:
        share, payout = score['share'], score['gain']
        if not 0. <= share <= 1. or (not score['active'] and payout != 0.):
            raise ValueError('active status, retreat gain and assigned share must agree')
        if score['active']:
            quality = payout/share if share else cap
            if quality > cap + 1e-12:
                raise ValueError('a reconstructed payout exceeds the public range')
            full.append(min(cap, quality))
    routed, reassigned = max(0., *realized), max(full)
    if routed > reassigned + 1e-12:
        raise ValueError('full assignment must allow retaining any gain offered by the routing choice')
    return realized, active, routed, reassigned


def summarize(data, cap, tail):
    primary, rescued, changed, routed, reassigned = [], [], [], [], []
    for realized, active, available, full in data:
        primary.append(realized[0])
        rescued.append(available if not active[0] else 0.)
        changed.append(available - realized[0] if active[0] else 0.)
        routed.append(available)
        reassigned.append(full)
    routing, full = mean(routed), mean(reassigned)
    if abs(mean(primary)+mean(rescued)+mean(changed)-routing) > 1e-12:
        raise ValueError('hindsight gains must decompose across the primary policy activity')
    bounds = [cap * (1.-lower_mean([1.-min(value, cap)/cap for value in values], tail))
              for values in (routed, reassigned)]
    by_arm = zip(*(row[0] for row in data), strict=True)
    return dict(primary_gain=mean(primary), hindsight_gain=routing, full_assignment_gain=full,
                best_single_arm=max(mean(gains) for gains in by_arm),
                primary_active=sum(row[1][0] for row in data),
                any_active=sum(any(row[1]) for row in data),
                inactive_primary_contribution=mean(rescued), active_primary_contribution=mean(changed),
                hindsight_upper=bounds[0], full_assignment_upper=bounds[1])


def scan(design, directory, tail):
    receipt = read_json(directory / 'verification.json')
    primary = design.study.PRIMARY
    ordered = (primary, *(arm for arm in design.study.ARMS if arm != primary))
    reported = {(row['family'], row['law'], row['arm']): row for row in read_csv(directory / 'report/cells.csv')
                if row['law'] in REGIMES and row['family'] != design.REFUSAL}
    paired = defaultdict(list)
    caps = {(family, law): ceiling_points(design.FAMILIES[family].baseline, design.ceiling(family, law))
            for family, law, _ in reported}
    for row in verified.verified_rows(design, directory):
        family, law = row['family'], row['law']
        if (family, law) in caps:
            for phase in PHASES:
                paired[family, law, phase].append(scores_at_clock(row['arms'], ordered, phase, caps[family, law]))
    expected = {(family, law, phase) for family, law in caps for phase in PHASES}
    if len(caps) != 20 or expected != paired.keys():
        raise ValueError(f'{design.BASE} must supply all twenty ordinary conditions at every clock')
    for (family, law, phase), data in sorted(paired.items()):
        count = len(data)
        for i, arm in enumerate(ordered):
            cell = reported[family, law, arm]
            if (count != int(cell['draws'])
                    or sum(record[1][i] for record in data) != int(cell[f'{phase}_active'])
                    or not isclose(mean(record[0][i] for record in data), float(cell[f'{phase}_gain']), abs_tol=1e-12,
                                   rel_tol=0.)):
                raise ValueError(f'gain or activity differs from the hosted report in {family}, {law}, {arm}, {phase}')
        yield dict(panel=design.BASE, family=family, law=law, clock=phase, draws=count,
                   signed_report=receipt['report'], signed_sha256=receipt['report_sha256'],
                   **summarize(data, caps[family, law], tail))


def describe(rows):
    averages = ('primary_gain', 'best_single_arm', 'hindsight_gain', 'full_assignment_gain',
                'inactive_primary_contribution', 'active_primary_contribution')
    return dict(conditions=len(rows), **{name: mean(row[name] for row in rows) for name in averages},
                primary_availability=mean(row['primary_active']/row['draws'] for row in rows),
                combined_availability=mean(row['any_active']/row['draws'] for row in rows),
                below={str(target): {kind: sum(row[f'{kind}_upper'] < target for row in rows)
                                     for kind in ('hindsight', 'full_assignment')} for target in TARGETS})


def report(directories, output):
    tail = ERROR/(2*len(COHORT)*20*len(PHASES))
    results = []
    for name, directory in zip(COHORT, directories, strict=True):
        design = import_module(f'wide_transfer.{name}')
        results.extend(scan(design, directory, tail))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / 'verified-policy-bank-ceiling.csv', results)
    write_json(output / 'verified-policy-bank-ceiling.json',
               dict(error=ERROR, per_bound_tail=tail,
                    by_clock={phase: describe([row for row in results if row['clock'] == phase]) for phase in PHASES},
                    by_panel={panel: {phase: describe([row for row in results if row['clock'] == phase
                                                     and row['panel'] == panel]) for phase in PHASES}
                              for panel in sorted({row['panel'] for row in results})}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for panel in COHORT:
        parser.add_argument(f"--{panel.replace('_', '-')}", type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report([getattr(args, panel) for panel in COHORT], args.output)
