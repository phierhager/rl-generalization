"""Compare repeated and capped execution conditional on their shared response fit."""

import argparse
from collections import defaultdict
from math import isclose
from pathlib import Path
from statistics import mean

from confirmatory.study import file_hash, read_csv, write_csv
from wide_transfer.context_repair import ARMS
from wide_transfer.guarded_transfer import OPERATIONAL
from wide_transfer.reset_role_evaluation import paired_lower


def report(diagnostics, registered, output):
    capped, repeated = ARMS[1:]
    modes = capped, repeated
    official = {(row['family'], row['arm']): row for row in read_csv(registered)
                if row['phase'] == 'final' and row['regime'] == 'dynamics' and row['arm'] in modes}
    source = defaultdict(dict)
    for row in read_csv(diagnostics):
        if row['law'] == 'dynamics' and row['arm'] in modes:
            key = row['family'], int(row['draw'])
            if row['arm'] in source[key]:
                raise ValueError('duplicate policy outcome for the shared context fit')
            source[key][row['arm']] = row
    groups, totals = defaultdict(list), defaultdict(list)
    for (family, _draw), arms in source.items():
        left, right = (arms[name] for name in modes)
        if left['fitted_both'] != right['fitted_both'] or left['completed_fit'] != right['completed_fit']:
            raise ValueError('the paired policies must share both the fit and its direction count')
        groups[family, left['fitted_both'] == 'True'].append((left, right))
        for mode in modes:
            totals[family, mode].append(float(arms[mode]['offered_value']))
    if len(official) != 6 or len(groups) != 6 or totals.keys() != official.keys() or any(
            len(values) != int(official[key]['draws']) or not isclose(
            mean(values), float(official[key]['offered_value']), rel_tol=0., abs_tol=1e-12)
            for key, values in totals.items()):
        raise ValueError('the exact assessment roster and full-cohort returns must reproduce')
    results = []
    digest, receipt = file_hash(diagnostics), file_hash(registered)
    tail = .05 / len(groups)
    for (family, both), pairs in sorted(groups.items()):
        cell = official[family, repeated]
        baseline = float(cell['reference'])
        width = float(cell['ceiling']) - baseline
        raw = [(float(left['offered_value']), float(right['offered_value'])) for left, right in pairs]
        first, second = (mean(values) - baseline for values in zip(*raw, strict=True))
        lift = [right - left for left, right in raw]
        results.append(dict(family=family, both_directions_fit=both, paired_draws=len(pairs),
                            capped_oracle_share=first / width, repeated_oracle_share=second / width,
                            repeated_oracle_share_at_full_assignment=second / (width * OPERATIONAL),
                            lift_oracle_share=mean(lift) / width, lift_lower_oracle_share=paired_lower(lift, tail) / width,
                            capped_active=sum(left['active'] == 'True' for left, _ in pairs),
                            repeated_active=sum(right['active'] == 'True' for _, right in pairs),
                            repeated_three_command_share=mean(float(right['three_response_use']) for _, right in pairs),
                            diagnostics_sha256=digest, registered_sha256=receipt))
    write_csv(output, results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--diagnostics', required=True, type=Path)
    parser.add_argument('--registered', default=Path(__file__).with_name('context-repair-panel-cells.csv'), type=Path)
    parser.add_argument('--output', required=True, type=Path)
    report(**vars(parser.parse_args()))
