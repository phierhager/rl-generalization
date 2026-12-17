"""Bound the gain available through the screened archive on verified held-out histories."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer import approval_freshness_attribution as verified
from wide_transfer import live_numeric_archive_screen_external as design
from wide_transfer.panel import REGIMES
from wide_transfer.study import upper_binomial


CLOCKS = 'early', 'sampled', 'final'
ERROR = .05


def opportunity(row):
    compared = (row['arms'][name] for name in (design.study.MATCHED, design.study.PRIMARY))
    fresh, archive = compared
    screenings = [event['start'] for arm in (fresh, archive) for event in arm['binding_events']
                  if event.get('transport_offered')]
    deltas = tuple(archive['scores'][phase]['gain'] - fresh['scores'][phase]['gain'] for phase in CLOCKS)
    screened = bool(screenings)
    unexplained = not screened and any(delta != 0. for delta in deltas)
    return screened, any(at >= row['switch'] for at in screenings), unexplained, deltas


def measure(directory):
    groups = defaultdict(list)
    for row in verified.verified_rows(design, directory):
        if row['law'] in REGIMES:
            groups[row['family'], row['law']].append(opportunity(row))
    expected = {(family, law) for family in design.NOMINATIONS for law in REGIMES}
    if set(groups) != expected:
        raise ValueError('the opportunity bound requires every ordinary family and law')
    for (family, law), entries in sorted(groups.items()):
        if len(entries) != len(design.study.DRAWS):
            raise ValueError('opportunity counts require all matched draws')
        scale = design.ceiling(family, law) - design.FAMILIES[family].baseline
        count = len(entries)
        screened, after_edit, unexplained, gains = zip(*entries, strict=True)
        if any(abs(value) * scale > 1. + 1e-12 for episode in gains for value in episode):
            raise ValueError('the gain difference exceeds the declared unit payoff span')
        possible = sum(screened) + sum(unexplained)
        event_upper = upper_binomial(possible, count, ERROR / len(expected))
        yield dict(family=family, law=law, nominated=design.NOMINATIONS[family] == law, draws=count,
                   any_screen=sum(screened), post_edit_screen=sum(after_edit), unlogged_gain_difference=sum(unexplained),
                   possible_opportunity=possible, opportunity_upper=event_upper, gain_lift_upper=event_upper / scale,
                   **{f'{phase}_point_lift': mean(delta) for phase, delta in zip(CLOCKS, zip(*gains, strict=True),
                                                                              strict=True)})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verified-report', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    write_csv(args.output, list(measure(args.verified_report)))
