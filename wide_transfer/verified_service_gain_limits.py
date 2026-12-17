"""Bound gain at unchanged admission and at unchanged assessed policy quality."""

import argparse
from collections import defaultdict
from csv import DictReader
from importlib import import_module
from math import isclose
from pathlib import Path
from statistics import mean

from confirmatory.study import read_json, write_csv, write_json
from online_split_audit import lower_mean
from wide_transfer import approval_freshness_attribution as verified
from wide_transfer.panel import REGIMES
from wide_transfer.study import upper_binomial


PANELS = (
    'live_additive_recipe_external', 'live_ordinary_readout_credit_external',
    'live_numeric_transition_pressure_external', 'live_unpaired_public_chart_external',
)
PHASES = verified.PHASES
TARGETS = .8, .9
ERROR = .05


def ceiling_points(floor, ceiling):
    if not 0. <= floor < ceiling <= 1.:
        raise ValueError('the bounded-reward analysis requires a declared payoff range')
    return (1. - floor) / (ceiling - floor)


def estimate(scores, cap, tail):
    active = 0
    service_only, observed = [], []
    for score in scores:
        admitted, share, gain = score['active'], score['share'], score['gain']
        if not 0. <= share <= 1. or (not admitted and gain != 0.):
            raise ValueError('invalid service assignment or nonzero fallback gain')
        if admitted:
            active += 1
        if admitted and share > 0.:
            raw_gain = max(0., gain / share)
            if raw_gain > cap + 1e-12:
                raise ValueError('the measured return exceeds the public payoff range')
            service_only.append(min(cap, raw_gain))
        else:
            service_only.append(cap)
        observed.append(gain)
    result = dict(draws=len(scores), active=active, gain=mean(observed),
                  max_gain_at_unit_return=cap, quality_only_point=cap * active / len(scores),
                  service_only_point=mean(service_only))
    result['quality_only_upper'] = cap * upper_binomial(active, len(scores), tail)
    result['service_only_upper'] = cap * (1. - lower_mean([1. - value / cap for value in service_only], tail))
    return result


def panel_rows(design, directory, tail):
    receipt = read_json(directory / 'verification.json')
    primary = design.study.PRIMARY
    groups = defaultdict(list)
    for row in verified.verified_rows(design, directory):
        family, law = row['family'], row['law']
        if law in REGIMES:
            for phase in PHASES:
                groups[family, law, phase].append(row['arms'][primary]['scores'][phase])
    with (directory / 'report' / 'cells.csv').open(encoding='utf-8', newline='') as file:
        cells = {(row['family'], row['law']): row for row in DictReader(file)
                 if row['arm'] == primary and row['law'] in REGIMES and row['family'] != design.REFUSAL}
    if len(cells) != 20 or set(groups) != {(family, law, phase) for family, law in cells for phase in PHASES}:
        raise ValueError('each study needs four ordinary families and all assessment clocks')
    for (family, law, phase), scores in sorted(groups.items()):
        registered = cells[family, law]
        cap = ceiling_points(design.FAMILIES[family].baseline, design.ceiling(family, law))
        result = estimate(scores, cap, tail)
        if (result['draws'] != int(registered['draws']) or result['active'] != int(registered[f'{phase}_active'])
                or not isclose(result['gain'], float(registered[f'{phase}_gain']), rel_tol=0., abs_tol=1e-12)):
            raise ValueError('gain and activity must reproduce the registered report')
        yield dict(panel=design.BASE, source_report=receipt['report'], source_sha256=receipt['report_sha256'],
                   family=family, law=law, clock=phase, paid_losses=registered['paid_losses'],
                   scope_failures=registered['scope_failures'], **result)


def describe(rows):
    counts = {}
    for target in TARGETS:
        quality = sum(row['quality_only_upper'] < target for row in rows)
        service = sum(row['service_only_upper'] < target for row in rows)
        both = sum(max(row['quality_only_upper'], row['service_only_upper']) < target for row in rows)
        counts[str(target)] = dict(need_better_service=quality, need_better_policy=service, need_both=both)
    return dict(conditions=len(rows), mean_gain=mean(row['gain'] for row in rows), below=counts)


def report(directories, output):
    designs = [import_module(f'wide_transfer.{name}') for name in PANELS]
    tail = ERROR / (2 * len(designs) * 20 * len(PHASES))
    rows = [row for design, directory in zip(designs, directories, strict=True)
            for row in panel_rows(design, directory, tail)]
    by_clock = {phase: describe([row for row in rows if row['clock'] == phase]) for phase in PHASES}
    by_law = {law: {phase: describe([row for row in rows if row['clock'] == phase and row['law'] == law])
                   for phase in PHASES} for law in sorted(REGIMES)}
    by_panel = {design.BASE: {phase: describe([row for row in rows
                                              if row['clock'] == phase and row['panel'] == design.BASE])
                             for phase in PHASES} for design in designs}
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / 'verified-service-gain-limits.csv', rows)
    write_json(output / 'verified-service-gain-limits.json',
               dict(error=ERROR, tail=tail, by_clock=by_clock, by_law=by_law, by_panel=by_panel))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for panel in PANELS:
        parser.add_argument(f"--{panel.replace('_', '-')}", type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report([getattr(args, panel) for panel in PANELS], args.output)
