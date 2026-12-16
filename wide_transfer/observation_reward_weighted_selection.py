"""Compare the protected credit screen with the two independent candidate scores."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean

from confirmatory.study import file_hash, read_csv, read_json, write_csv
from wide_transfer import observation_reward_weighted_report as report


study = report.study
WEIGHTED = study.acquisition.BALANCED, study.original.LONG, study.SUCCESS


def replay(directory):
    receipt = read_json(directory / 'verification.json')
    if receipt['registration'] != report.lock() or receipt['exact_replays'] != len(study.DRAWS) + 1:
        raise ValueError('require the complete independently verified credit comparison')
    archives = {int(row['draw']): row for row in read_csv(directory / 'verified-sources.csv')}
    rows, groups = [], defaultdict(list)
    for draw in study.DRAWS:
        path = directory / 'sources' / f'draw-{draw}.csv'
        digest = file_hash(path)
        if digest != archives[draw]['csv_sha256']:
            raise ValueError('use the original authenticated roster')
        for (family, law), batch in report.load(draw, path):
            selected = batch[report.MAIN]
            if selected['refused'] == 'True':
                continue
            reference, weighted, chosen = (float(batch[arm]['gain']) for arm in (report.SAME_DATA, WEIGHTED, report.MAIN))
            item = dict(family=family, law=law, draw=draw, fit_sha256=selected['fit_sha256'], source_sha256=digest,
                        picked_weighted=selected['selected_credit'] == study.SUCCESS,
                        screen_lift=float(selected['screen_weighted']) - float(selected['screen_return']),
                        matched_lift=weighted-reference, gain_return=reference, gain_weighted=weighted, gain_selected=chosen,
                        gain_assessment_max=max(reference, weighted), improvement_left_in_pair=max(reference, weighted)-chosen)
            rows.append(item)
            groups[family, law].append(item)

    cells = []
    for (family, law), group in sorted(groups.items()):
        chosen = [row for row in group if row['picked_weighted']]
        fields = ('gain_return', 'gain_weighted', 'gain_selected', 'gain_assessment_max', 'improvement_left_in_pair')
        cells.append(dict(family=family, law=law, draws=len(group), weighted_choices=len(chosen),
                          weighted_reversals=sum(row['matched_lift'] < 0. for row in chosen),
                          missed_positive=sum(not row['picked_weighted'] and row['matched_lift'] >= .05 for row in group),
                          selected_mean_screen=mean(row['screen_lift'] for row in chosen) if chosen else None,
                          selected_mean_lift=mean(row['matched_lift'] for row in chosen) if chosen else None,
                          **{field: mean(row[field] for row in group) for field in fields}))
    return rows, cells


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--verified-report', type=Path, required=True)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    matched, cells = replay(args.verified_report)
    write_csv(args.output / 'selection-matches.csv', matched)
    write_csv(args.output / 'selection-cells.csv', cells)
