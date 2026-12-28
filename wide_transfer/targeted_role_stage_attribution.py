"""Locate the acquisition and repair stages reached in authenticated histories."""

import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path

from confirmatory.study import write_csv
from wide_transfer import public_ordered_composition as composition
from wide_transfer import public_targeted_role_evaluation as study
from wide_transfer.panel import REGIMES


def read_cases(source):
    groups, seen = defaultdict(list), set()
    for member in sorted(source.glob('*.jsonl.gz')):
        with gzip.open(member, 'rt', encoding='utf-8') as stream:
            for line in stream:
                row = json.loads(line)
                identity = row['family'], row['law'], row['draw']
                if identity in seen or set(row['arms']) != set(study.ARMS):
                    raise ValueError('each registered identity needs one complete paired record')
                seen.add(identity)
                if row['law'] in REGIMES:
                    groups[identity[:2]].append(row)
    if len(groups) != 20 or any(len(rows) != len(study.DRAWS) for rows in groups.values()):
        raise ValueError('use all authenticated ordinary draws for the frozen panel')
    return groups


def summarize(rows, arm, phase):
    cases = [row['arms'][arm] for row in rows]
    if phase == 'initial':
        trials = [case['trials'][:1] for case in cases]
    else:
        trials = [tuple(attempt for attempt in case['trials'] if attempt['start'] >= row['switch'])
                  for row, case in zip(rows, cases, strict=True)]

    def reached(condition):
        return sum(any(condition(attempt) for attempt in attempts) for attempts in trials)

    def recorded(flag):
        return reached(lambda attempt: attempt[flag] is True) if arm != study.REFERENCE else None

    scores = 'early' if phase == 'initial' else 'final'
    return dict(draws=len(rows), attempts=sum(map(len, trials)),
                fit_attempted=reached(lambda _: True),
                frame=recorded('role_frame'), path=recorded('role_path'), targeted=recorded('targeted'),
                graph_query=reached(lambda attempt: attempt['graph_tested'] > 0),
                positive_graph_query=reached(lambda attempt: attempt['graph_positive'] > 0),
                gain_unresolved=reached(lambda attempt: attempt['status'] == 'gain_unresolved'),
                pressure_loss=reached(lambda attempt: attempt['status'] == 'probe_loss'),
                graph_approval=reached(lambda attempt: attempt['approval'] and attempt['route'] == composition.TAG),
                any_approval=reached(lambda attempt: attempt['approval']),
                active_at_checkpoint=sum(case['scores'][scores]['active'] for case in cases))


def report(source):
    for (family, law), rows in sorted(read_cases(source).items()):
        for arm in study.ARMS:
            for phase in ('initial', 'repair'):
                yield dict(family=family, law=law, arm=arm, phase=phase, **summarize(rows, arm, phase))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    write_csv(args.output, list(report(args.source)))
