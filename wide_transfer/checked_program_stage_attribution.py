"""Locate which acquisition, certification and repair stages transferred."""

import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer import aggregate_fragment_credit as fragments
from wide_transfer import cyclic_motion as motion
from wide_transfer import public_graph_program as graph
from wide_transfer import public_program_evaluation as study
from wide_transfer import public_rooted_composition as rooted


MODELS = dict(rooted=rooted.TAG, circular=motion.TAG, fragments=fragments.TAG, weighted_graph=graph.TAG)
PHASES = 'initial', 'before_edit', 'after_edit'


def groups(source, design):
    cases, found = defaultdict(list), set()
    for member in sorted(source.glob('*.jsonl.gz')):
        with gzip.open(member, 'rt', encoding='utf-8') as stream:
            for line in stream:
                row = json.loads(line)
                key = row['family'], row['law']
                identity = *key, row['draw']
                if identity in found or set(row['arms']) != set(study.ARMS):
                    raise ValueError('a registered identity needs exactly one complete paired outcome')
                found.add(identity)
                cases[key].append(row)
    expected = {(family, law, draw) for family in design.FAMILIES for law in design.regimes(family) for draw in study.DRAWS}
    if found != expected:
        raise ValueError('stage attribution requires the complete authenticated roster')
    return cases


def trials(case, arm, phase):
    attempts = case['arms'][arm]['trials']
    if phase == 'initial':
        return attempts[:1]
    if phase == 'before_edit':
        return tuple(trial for trial in attempts[1:] if trial['start'] < case['switch'])
    return tuple(trial for trial in attempts[1:] if trial['start'] >= case['switch'])


def stages(rows, arm, phase):
    cohort = [case['arms'][arm] for case in rows]
    attempts = [trials(case, arm, phase) for case in rows]

    def reached(predicate):
        return sum(any(predicate(trial) for trial in draws) for draws in attempts)

    approved = reached(lambda trial: trial['approval'])
    eligible = {key: reached(lambda trial: trial['approval'] and trial['route'] == tag) for key, tag in MODELS.items()}
    result = dict(draws=len(rows), attempted=reached(lambda _: True), attempts=sum(map(len, attempts)),
                  role_frame=reached(lambda trial: trial['role_frame'] is True),
                  rooted_fit=reached(lambda trial: trial['tree'] is True),
                  circle_fit=reached(lambda trial: trial['cyclic'] is True),
                  fragments_fit=reached(lambda trial: trial['fragments'] is True),
                  graph_frame=reached(lambda trial: trial['preview'] is True),
                  graph_codec=reached(lambda trial: trial['preview_codecs'] > 0),
                  graph_query=reached(lambda trial: trial['preview_probes'] > 0),
                  gain_unresolved=reached(lambda trial: trial['status'] == 'gain_unresolved'),
                  pressure_loss=reached(lambda trial: trial['status'] == 'probe_loss'),
                  approved=approved,
                  fallback_approvals=reached(lambda trial: trial['approval'] and trial['route'] not in MODELS.values()),
                  reused=reached(lambda trial: trial['approval'] and trial['reused']))
    result.update({f'{key}_approvals': value for key, value in eligible.items()})
    if phase == 'after_edit':
        result['structural_alarm'] = sum(any(at >= case['switch'] and cause.startswith('checked_')
                                             for at, cause in item['alarms'])
                                         for case, item in zip(rows, cohort, strict=True))
        for clock in ('early', 'sampled', 'final'):
            active = [item['scores'][clock] for item in cohort if item['scores'][clock]['active']]
            result[f'{clock}_active'] = len(active)
            result[f'{clock}_gain_among_active'] = mean(entry['gain'] for entry in active) if active else None
    return result


def report(source, design):
    for (family, law), rows in sorted(groups(source, design).items()):
        if design.FAMILIES[family].qualified:
            for arm in study.ARMS:
                for phase in PHASES:
                    yield dict(family=family, law=law, arm=arm, phase=phase, **stages(rows, arm, phase))


if __name__ == '__main__':
    from wide_transfer import public_program_external as design

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    write_csv(args.output, list(report(args.source, design)))
