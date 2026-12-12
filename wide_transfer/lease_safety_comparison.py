"""Compare the fresh and cumulative safety decisions of completed protected panels."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import median

from confirmatory.study import file_hash, read_csv, write_csv, write_json
from wide_transfer.panel import REGIMES
from wide_transfer.protected_research_ledger import PANELS
from wide_transfer.triggered_audit_transfer import PHASES


LIMIT = .05
BOUNDS = ('fresh_harm_upper', 'conditional_upper', 'paid_upper', 'direct_loss_upper', 'integrated_upper')
THROUGH = 'context-repair'


def classify(cell):
    prospective = float(cell['fresh_harm_upper'])
    conditional = float(cell['conditional_upper']) if cell['conditional_upper'] else None
    paid = float(cell['paid_upper'])
    direct = float(cell['direct_loss_upper'])
    integrated = float(cell['integrated_upper'])
    fresh = prospective <= LIMIT and conditional is not None and conditional <= LIMIT
    cumulative = max(direct, integrated) <= LIMIT
    both = fresh and cumulative and paid <= LIMIT
    if both != (cell['risk_pass'] == 'True'):
        raise ValueError('the two safety components must reproduce the frozen primary verdict')
    return dict(fresh_pass=fresh, cumulative_pass=cumulative, paid_pass=paid <= LIMIT,
                combined_pass=both, oracle_80=cell['oracle_80'] == 'True',
                integrated_only=integrated > LIMIT >= direct,
                fresh_upper=max(prospective, conditional) if conditional is not None else None,
                cumulative_upper=max(direct, integrated))


def detail(root):
    scopes, results = [], []
    cutoff = next(index for index, (panel, _, _) in enumerate(PANELS) if panel == THROUGH)
    for panel, arm, interpretation in PANELS[:cutoff + 1]:
        if interpretation != 'operational mixture':
            continue
        path = root / f'{panel}-panel-cells.csv'
        cells = read_csv(path)
        if not set(BOUNDS) <= cells[0].keys():
            continue
        scopes.append(panel)
        digest = file_hash(path)
        phases = defaultdict(dict)
        for cell in cells:
            if cell['qualified'] == 'True' and cell['arm'] == arm:
                row = phases[cell['family'], cell['regime']]
                if cell['phase'] in row:
                    raise ValueError('duplicate registered comparison clock')
                row[cell['phase']] = classify(cell)
        for (family, law), pairs in sorted(phases.items()):
            if set(pairs) != set(PHASES):
                raise ValueError('the comparison requires both registered recovery clocks')
            record = dict(panel=panel, family=family, law=law, ordinary=law in REGIMES,
                          source_sha256=digest)
            for phase, statistics in pairs.items():
                record.update({f'{phase}_{key}': value for key, value in statistics.items()})
            results.append(record)
    return scopes, results


def summarize(rows):
    def at_both(row, key):
        return all(row[f'{phase}_{key}'] for phase in PHASES)

    final = PHASES[-1]
    fresh = [row for row in rows if at_both(row, 'fresh_pass')]
    fresh_only = [row for row in fresh if not at_both(row, 'cumulative_pass')]
    final_only = [row for row in rows if row[f'{final}_fresh_pass'] and not row[f'{final}_cumulative_pass']]
    return dict(conditions=len(rows), fresh_both_clocks=len(fresh),
                cumulative_both_clocks=sum(at_both(row, 'cumulative_pass') for row in rows),
                combined_both_clocks=sum(at_both(row, 'combined_pass') for row in rows),
                fresh_both_cumulative_failure=len(fresh_only),
                final_fresh_cumulative_failure=len(final_only),
                final_integrated_only_among_fresh_failures=sum(row[f'{final}_integrated_only'] for row in final_only),
                joint_80_before_cumulative_check=sum(at_both(row, 'oracle_80') for row in fresh),
                joint_80_after_cumulative_check=sum(at_both(row, 'oracle_80') and at_both(row, 'combined_pass') for row in rows),
                median_final_upper_difference=median(row[f'{final}_cumulative_upper'] - row[f'{final}_fresh_upper']
                                                    for row in final_only) if final_only else None)


def report(output):
    scopes, rows = detail(Path(__file__).resolve().parent)
    breakdown = {group: summarize([row for row in rows if row['ordinary'] == flag])
                 for group, flag in (('ordinary', True), ('adverse', False))}
    summary = dict(panels=scopes, families=len({row['family'] for row in rows}), **breakdown)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / 'lease-safety-comparison.csv', rows)
    write_json(output / 'lease-safety-comparison.json', summary)
    print(summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    report(**vars(parser.parse_args()))
