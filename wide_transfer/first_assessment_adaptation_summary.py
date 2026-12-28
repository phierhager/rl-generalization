"""Compare stationary certification and adaptation in the authenticated first-assessment ledger."""

import argparse
from collections import Counter, defaultdict
from csv import DictReader
from hashlib import sha256
from pathlib import Path
from statistics import mean

from confirmatory.study import write_json


LAWS = 'stationary', 'dynamics', 'objective', 'observation', 'actions'
EDITS = LAWS[1:]


def indicator(row, key):
    field = row[key]
    if field not in ('True', 'False'):
        raise ValueError(f'{key} must be a recorded boolean')
    return field == 'True'


def families(source):
    with source.open(encoding='utf-8', newline='') as stream:
        groups = defaultdict(dict)
        for row in DictReader(stream):
            family = row['family']
            law = row['regime']
            if law in groups[family] or law not in LAWS:
                raise ValueError('each ledger family must have one result for each ordinary law')
            groups[family][law] = row
    if any(set(laws) != set(LAWS) or len({cell['panel'] for cell in laws.values()}) != 1 for laws in groups.values()):
        raise ValueError('compare matched ordinary conditions in the first qualifying study per family')
    return groups


def outcome(row, target):
    gain = all(indicator(row, f'{phase}_oracle_{target}') for phase in ('sampled', 'final'))
    harm = all(indicator(row, f'{phase}_risk_pass') for phase in ('sampled', 'final'))
    joint = indicator(row, f'joint_{target}')
    if joint != (gain and harm):
        raise ValueError('a joint clearance must agree with both recorded components')
    if joint:
        return 'joint'
    if harm:
        return 'harm_only'
    if gain:
        return 'gain_only'
    return 'neither'


def leave_study_out(records):
    """Use the same small-sample smoothing in both retrospective forecasts."""
    totals = Counter()
    excluded = Counter()
    for panel, law, stationary, success in records:
        for key in ((law,), (law, stationary)):
            totals[key, 'trials'] += 1
            totals[key, 'hits'] += success
            excluded[panel, key, 'trials'] += 1
            excluded[panel, key, 'hits'] += success
    errors_by_law, errors_with_stationary = [], []
    for panel, law, stationary, success in records:
        for key, errors in (((law,), errors_by_law), ((law, stationary), errors_with_stationary)):
            n = totals[key, 'trials'] - excluded[panel, key, 'trials']
            hits = totals[key, 'hits'] - excluded[panel, key, 'hits']
            probability = (hits + .5) / (n + 1.)
            errors.append((success - probability) ** 2)
    return dict(law=mean(errors_by_law), law_and_stationary=mean(errors_with_stationary))


def summarize(groups, target):
    results = {key: {law: outcome(cell, target) for law, cell in conditions.items()}
               for key, conditions in groups.items()}
    by_stationary = {}
    records = []
    for stationary in (False, True):
        eligible = [family for family, row in results.items() if (row['stationary'] == 'joint') == stationary]
        counts_by_law = {law: Counter(results[family][law] for family in eligible) for law in EDITS}
        counts_by_family = Counter(sum(results[family][law] == 'joint' for law in EDITS) for family in eligible)
        by_stationary['cleared' if stationary else 'missed'] = dict(
            families=len(eligible), edit_counts=dict(sorted(counts_by_family.items())), by_law=counts_by_law)
        records.extend((groups[family][law]['panel'], law, stationary, results[family][law] == 'joint')
                       for family in eligible for law in EDITS)
    return dict(stationary=by_stationary, edited_conditions=len(records), brier=leave_study_out(records))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ledger', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    groups = families(args.ledger)
    studies = {cell['panel'] for laws in groups.values() for cell in laws.values()}
    by_target = {target: summarize(groups, target) for target in (80, 90)}
    write_json(args.output, dict(ledger=sha256(args.ledger.read_bytes()).hexdigest(), families=len(groups),
                                studies=len(studies), comparison=by_target))


if __name__ == '__main__':
    main()
