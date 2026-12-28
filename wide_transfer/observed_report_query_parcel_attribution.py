"""Compare exact bank forecasts with authenticated masked parcel discovery."""

import argparse
from fractions import Fraction
from pathlib import Path

from confirmatory.study import read_csv, read_json, write_csv
from wide_transfer import observation_binding_transfer_external as panel
from wide_transfer import observed_report_query_development as study
from wide_transfer import observed_report_query_report as report
from wide_transfer.offline_coherent_query_bank import threshold_probability


def replay(directory):
    verification = read_json(directory/'verification.json')
    if verification['registration'] != report.lock() or verification['exact_replays'] != len(study.DRAWS)+1:
        raise ValueError('require the independently reproduced coherent-query comparison')
    parcel, law = report.PARCEL
    task = panel.TASKS[parcel]
    target = {task.permutation[1+label]: task.expert(10+label, label, 'stationary')
              for label in range(3)}
    for draw in study.DRAWS:
        rows = [row for row in read_csv(directory/'sources'/f'draw-{draw}.csv')
                if row['family']==parcel and row['law']==law]
        seed = f'{study.NAMESPACE}:{parcel}:{draw}'
        for row in rows:
            arm = row['arm']
            (first, later, _, _, _, learned, programs, activated), _ = study.collect(panel, parcel, law, seed, arm)
            if (row['first_sha256'] != study.previous.encoding(first) or row['followup_sha256'] != study.previous.encoding(later)
                    or row['program_sha256'] != study.previous.encoding(programs) or row['activated'] != str(activated)):
                raise ValueError('the forecast requires the original protected outcomes and programme assignment')
            exact = bool(learned and learned.period==task.period and len(learned.report_groups)==1
                         and set(learned.report_groups[0])==set(target) and learned.queries==(task.permutation[10],))
            if not activated:
                probabilities = [Fraction(3,4)*threshold_probability(Fraction(1,3))]*study.FOLLOWUP
            elif exact:
                probabilities = []
                proportions = [Fraction(sum(command==target[word] for word,command in zip(learned.report_groups[0], labels[0], strict=True)),3)
                               for _, labels in programs]
                if arm == study.COHERENT:
                    probabilities = [threshold_probability(proportions[i%len(programs)]) for i in range(study.FOLLOWUP)]
                else:
                    probabilities = [threshold_probability(sum(proportions)/len(proportions))]*study.FOLLOWUP
            else:
                probabilities = []
            miss = Fraction(1)
            for probability in probabilities:
                miss *= 1-probability
            yield dict(family=parcel, law=law, draw=draw, arm=arm, activated=activated, exact_group=exact,
                       observed_positive=int(row['followup_positive']),
                       forecast_positive=float(sum(probabilities)) if probabilities else None,
                       forecast_any=float(1-miss) if probabilities else None)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--verified-report', type=Path, required=True)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    write_csv(args.output,list(replay(args.verified_report)))
