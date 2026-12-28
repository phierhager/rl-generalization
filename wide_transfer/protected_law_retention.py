"""Measure how late stationary qualification carries across edits in the verified ledger."""

import argparse
from collections import Counter, defaultdict
import csv
from itertools import product
from pathlib import Path

from confirmatory.study import write_csv


REGIMES = 'stationary', 'dynamics', 'objective', 'observation', 'actions'
EDITED = REGIMES[1:]


def first_families(source):
    families = defaultdict(dict)
    with source.open(newline='', encoding='utf-8') as stream:
        for row in csv.DictReader(stream):
            family, regime = row['family'], row['regime']
            if regime in families[family]:
                raise ValueError(f'{family} has multiple first assessments for {regime}')
            families[family][regime] = row
    for family, laws in families.items():
        comparison = {(row['panel'], row['primary_arm'], row['comparison']) for row in laws.values()}
        if set(laws) != set(REGIMES) or len(comparison) != 1:
            raise ValueError(f'{family} needs all five laws scored by the same first learner')
    return list(families.values())


def meets(laws, regimes, target, metric):
    fields = dict(gain=f'oracle_{target}', safety='risk_pass')
    return all(laws[regime][f'{phase}_{fields[metric]}'] == 'True'
               for phase, regime in product(('sampled', 'final'), regimes))


def assessment(families, regimes, target):
    states = Counter()
    studies, passes = Counter(), Counter()
    for laws in families:
        panel = laws['stationary']['panel']
        gain = meets(laws, regimes, target, 'gain')
        safe = meets(laws, regimes, target, 'safety')
        joint = all(laws[regime][f'joint_{target}'] == 'True' for regime in regimes)
        if joint != (gain and safe):
            raise ValueError(f'joint ledger score disagrees with separate gain and harm gates in {panel}')
        states[gain, safe] += 1
        studies[panel] += 1
        passes[panel] += joint
    count, total = states[True, True], len(families)
    held_out = [(count - passes[panel]) / (total - size) for panel, size in studies.items() if total > size]
    return dict(families=total, studies=len(studies), joint=count, gain_only=states[True, False],
                safety_only=states[False, True], neither=states[False, False],
                proportion=count / total if total else None,
                omit_one_study_min=min(held_out, default=None), omit_one_study_max=max(held_out, default=None))


def retention(families):
    modes = 'all', *sorted({f['stationary']['comparison'] for f in families})
    for target, mode, stationary_pass in product((80, 90), modes, (True, False)):
        cohort = [laws for laws in families if (mode == 'all' or laws['stationary']['comparison'] == mode) and
                  (laws['stationary'][f'joint_{target}'] == 'True') == stationary_pass]
        for regimes in (*[(regime,) for regime in EDITED], EDITED):
            yield dict(target=target, comparison=mode, stationary_pass=stationary_pass, law='+'.join(regimes),
                       **assessment(cohort, regimes, target))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    write_csv(args.output, list(retention(first_families(args.source))))
