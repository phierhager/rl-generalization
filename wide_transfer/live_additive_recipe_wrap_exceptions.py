"""Replay all successful counterweight observation repairs from signed histories."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from confirmatory.study import read_csv, write_csv
from wide_transfer import approval_freshness_attribution as verification
from wide_transfer import live_additive_recipe_wrap_audit as audit


def roster(directory):
    arm = audit.design.study.PRIMARY
    cell, = [row for row in read_csv(directory / 'report' / 'cells.csv')
             if (row['family'], row['law'], row['arm']) == (audit.BALANCE, 'observation', arm)]
    selected = []
    for row in verification.verified_rows(audit.design, directory):
        if (row['family'], row['law']) != (audit.BALANCE, 'observation'):
            continue
        trace = row['arms'][arm]
        if not trace['scores']['final']['active']:
            continue
        starts = {event['start'] for event in trace['binding_events']
                  if event.get('recipe_nomination') and event['accepted']}
        matching = [trial for trial in trace['trials'] if trial['approval'] and trial['start'] >= row['switch']
                    and trial['finish'] <= row['clocks']['final'] and trial['start'] in starts]
        if len(matching) != 1:
            raise ValueError('each active counterweight history must identify its fresh recipe repair')
        selected.append((row, matching[0]['start']))
    if len(selected) != int(cell['final_active']) or len(selected) != int(cell['recipe_fresh_by_final']):
        raise ValueError('require every counterweight observation repair in the signed verdict')
    return selected


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--verified-report', type=Path, required=True)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--workers', type=int, default=2)
    args = cli.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, list(pool.map(audit.replay, roster(args.verified_report))))
