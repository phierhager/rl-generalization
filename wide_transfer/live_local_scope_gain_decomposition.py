"""Attribute the signed gain gap to release, assignment, and policy quality."""

import argparse
from collections import defaultdict
from importlib import import_module
from math import isclose
from pathlib import Path
from statistics import mean

from confirmatory.study import read_csv, write_csv
from online_split_audit import lower_mean
from wide_transfer import approval_freshness_attribution as freshness
from wide_transfer.panel import REGIMES
from wide_transfer.study import upper_binomial


DESIGNS = 'live_local_history_scope_study', 'live_local_scope_transfer_external'
ERROR = .05


def summarize(design, directory):
    signed = {(cell['family'], cell['law'], cell['arm']): cell
              for cell in read_csv(directory / 'report' / 'cells.csv') if cell['law'] in REGIMES}
    groups = defaultdict(list)
    for row in freshness.verified_rows(design, directory):
        family, law = row['family'], row['law']
        if law not in REGIMES:
            continue
        for arm, trace in row['arms'].items():
            for clock in freshness.PHASES:
                score = trace['scores'][clock]
                share = score['share'] if score['active'] else 0.
                if (not 0. <= share <= 1. or score['gain'] > share + 1.e-12
                        or not score['active'] and score['gain'] != 0.):
                    raise ValueError('the recorded gain must obey the certified assignment and oracle limit')
                groups[family, law, arm, clock].append((int(score['active']), share, score['gain']))

    if set(groups) != {(*key, clock) for key in signed for clock in freshness.PHASES}:
        raise ValueError('the gap decomposition requires the complete ordinary roster')
    tail = ERROR / (2 * len(groups))
    for (family, law, arm, clock), observed in sorted(groups.items()):
        active, shares, gains = zip(*observed, strict=True)
        n, availability, assignment, gain = len(observed), mean(active), mean(shares), mean(gains)
        archived = signed[family, law, arm]
        if (n != int(archived['draws']) or sum(active) != int(archived[f'{clock}_active'])
                or not isclose(gain, float(archived[f'{clock}_gain']), rel_tol=0., abs_tol=1.e-12)):
            raise ValueError('the derived gap must reproduce the signed gain and activity')
        availability_upper = upper_binomial(sum(active), n, tail)
        assignment_upper = min(availability_upper, 1. - lower_mean([1. - value for value in shares], tail))
        yield dict(family=family, law=law, arm=arm, clock=clock, histories=n, gain=gain,
                   availability=availability, assignment=assignment, inactive_gap=1. - availability,
                   assignment_gap=availability - assignment, quality_gap=assignment - gain,
                   assigned_policy_quality=gain / assignment if assignment else None,
                   availability_upper=availability_upper, assignment_upper=assignment_upper,
                   simultaneous_error=ERROR, per_bound_tail=tail)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--design', choices=DESIGNS, required=True)
    parser.add_argument('--verified-report', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    design = import_module(f'wide_transfer.{args.design}')
    write_csv(args.output, list(summarize(design, args.verified_report)))
