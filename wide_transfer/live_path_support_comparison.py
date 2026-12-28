"""Compare first-active path support across published protected transfer panels."""

import argparse
from collections import defaultdict
from math import isclose
from pathlib import Path
from statistics import mean

from confirmatory.study import file_hash, read_csv, write_csv
from wide_transfer.verify import ROOT


PANELS = (
    ('observation-live-credit-transfer-external', 'screened_reward_credit', 'first_active'),
    ('live-report-group-external', 'report_groups_with_coherent_queries', None),
    ('live-event-order-external', 'live_event_order_adaptive_queries', 'active'),
    ('live-frame-memory-external', 'live_framed_memory_checked_readmission', 'active'),
    ('live-action-memory-external', 'live_transported_action_memory', 'active'),
)


def summarize(repository=ROOT / 'wide_transfer'):
    for panel, arm, cohort in PANELS:
        path = repository / f'{panel}-path-support.csv'
        cells = {(row['family'], row['law'], row['arm']): row for row in read_csv(repository / f'{panel}-cells.csv')}
        groups = defaultdict(list)
        identities = set()
        for row in read_csv(path):
            if row['arm'] != arm or cohort is not None and cohort not in row['cohort'].split():
                continue
            key = row['family'], row['law'], arm
            identity = (*key, row['draw'], row['shard'])
            if identity in identities or len(bytes.fromhex(row['source_sha256'])) != 32 or key not in cells:
                raise ValueError('require unique audited paths with a matching signed comparison cell')
            identities.add(identity)
            statuses = 'compatible', 'early_retreat', 'zero_propensity'
            if sum(int(row[status]) for status in statuses) != int(row['assessments']) or not isclose(
                    sum(float(row[f'{status}_gain']) for status in statuses), float(row['gain']), abs_tol=1e-12):
                raise ValueError('support classes must reproduce each replayed path count and gain')
            groups[key].append(row)

        for key, rows in sorted(groups.items()):
            count = sum(int(row['assessments']) for row in rows)
            zero = sum(int(row['zero_propensity']) for row in rows)
            measured = [row for row in rows if row.get('query_supported') not in ('', None)]
            zero_measured = sum(int(row['zero_propensity']) for row in measured)
            queried = sum(int(row['query_supported']) for row in measured)
            if not 0 <= zero <= count or not 0 <= queried <= zero_measured <= zero:
                raise ValueError('queried programs can explain at most the measured zero-propensity paths')
            cell = cells[key]
            yield dict(panel=panel, family=key[0], law=key[1], arm=arm, histories=len(rows), paths=count,
                       scout_zero_paths=zero, scout_zero_share=zero / count,
                       mean_gain_on_sample=mean(float(row['gain']) for row in rows),
                       mean_zero_propensity_gain=mean(float(row['zero_propensity_gain']) for row in rows),
                       final_cell_gain=float(cell['final_gain']), final_cell_active=int(cell['final_active']) / int(cell['draws']),
                       zero_paths_checked_against_query_bank=zero_measured, zero_paths_supported_by_query_bank=queried,
                       source_sha256=file_hash(path))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, required=True)
    options = cli.parse_args()
    write_csv(options.output, list(summarize()))
