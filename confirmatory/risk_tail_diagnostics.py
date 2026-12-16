"""Check previously signed risk forecasts at their deployment thresholds."""

import argparse
from collections import defaultdict
from csv import DictReader
from io import TextIOWrapper
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

from confirmatory.report import qualify
from confirmatory.study import file_hash, write_csv
from frontier import ALPHA


ARCHIVES = {
    'certificate': '56c864b99a3ce2051dee6fddcf43aa0e9692eaad4da7fe00577e687dae1a5db6',
    'centered': 'b1ab3b6bef58a2dc24d68e98af005f70ae8c90da11903fb4b272c87e574aae3c',
    'native': 'dc5ea6e6ba053b8e0c03faa9d0026d0ba05c43a91126eb8436a08ef8b6d955ed',
}


def read_archive(label, path):
    if file_hash(path) != ARCHIVES[label]:
        raise ValueError(f'the archived digest changed for {label}')
    with ZipFile(path) as archive:
        with archive.open('observations.csv') as source:
            audit = [row for row in DictReader(TextIOWrapper(source)) if row['method'] == 'audit']
        with archive.open('predictor_scores.csv') as source:
            scores = list(DictReader(TextIOWrapper(source)))
    if any(row['split'] != 'heldout' for row in audit):
        raise ValueError('the signed report includes an unexpected audit split')
    return audit, scores


def gain_label(value):
    if value < 0.:
        return 'harmful'
    return 'tie' if value == 0. else 'positive'


def select_displacement(rows):
    """Choose one eligible candidate per scored case by the forecast displacement."""
    winners = {}
    for row in rows:
        case = row['case_id']
        key = row['predicted_mass'], row['predicted_gain'], row['candidate_id']
        if case not in winners or key > winners[case][0]:
            winners[case] = key, row
    return [row for _, row in winners.values()]


def deployment_rows(rows, low, trials, identity):
    selected = [row for row in low if qualify(row['risk'], row['predicted_gain'])]
    for mode, group in (('all_accepted', selected), ('maximum_displacement', select_displacement(selected))):
        displaced = [row for row in group if row['raw_mass'] > 0.]
        harmful = sum(row['raw_gain'] < 0. for row in group)
        harmed_displaced = sum(row['raw_gain'] < 0. for row in displaced)
        findings = dict(accepted=len(group), below_risk_threshold=len(low),
                        candidate_pool=len(rows), distinct_cases=trials, accepted_cases=len({row['case_id'] for row in group}),
                        accepted_datasets=len({row['dataset_id'] for row in group}),
                        harmful=harmful, accepted_with_displacement=len(displaced), harmful_with_displacement=harmed_displaced)
        if group:
            findings.update(mean_forecast_risk=mean(row['risk'] for row in group), actual_harm=harmful / len(group),
                            mean_raw_gain=mean(row['raw_gain'] for row in group), mean_raw_mass=mean(row['raw_mass'] for row in group))
        if displaced:
            findings.update(forecast_risk_with_displacement=mean(row['risk'] for row in displaced),
                            actual_harm_with_displacement=harmed_displaced / len(displaced))
        if mode == 'maximum_displacement':
            findings.update(gain_per_case=sum(row['raw_gain'] for row in group) / trials,
                            mass_per_case=sum(row['raw_mass'] for row in group) / trials)
        yield dict(**identity, mode=mode, **findings)


def measurements(label, audit, signed):
    by_family = defaultdict(list)
    for row in audit:
        by_family[row['family']].append(row)
    for score in signed:
        family, predictor, trained_against = (score[key] for key in ('family', 'predictor', 'evaluated_generator'))
        forecast = predictor if trained_against == 'all' else predictor + '_other_generator'
        pool = [row for row in by_family[family] if row.get(f'{forecast}_risk', '') != ''
                and (trained_against == 'all' or row['generator'] == trained_against)]
        observations = [dict(case_id=row['case_id'], dataset_id=row['dataset_id'], candidate_id=row['candidate_id'],
                             raw_gain=float(row['raw_gain']), raw_mass=float(row['raw_mass']),
                             risk=float(row[f'{forecast}_risk']), predicted_gain=float(row[f'{forecast}_gain']),
                             predicted_mass=float(row[f'{forecast}_mass'])) for row in pool]
        if len(observations) != int(score['candidates']):
            raise ValueError(f'{label}/{family}/{predictor} failed to reproduce its signed candidate count')
        decompose = defaultdict(list)
        for row in observations:
            decompose[gain_label(row['raw_gain'])].append(row)
        errors = [(row['risk'] - (row['raw_gain'] < 0.)) ** 2 for row in observations]
        if abs(mean(errors) - float(score['brier'])) > 1e-12:
            raise ValueError(f'{label}/{family}/{predictor} failed to reproduce its signed Brier score')
        identity = dict(release=label, family=family, predictor=predictor, evaluated_generator=trained_against)
        partition = []
        for outcome, rows in sorted(decompose.items()):
            partition.append(dict(**identity, outcome=outcome, count=len(rows), fraction=len(rows) / len(observations),
                                  mean_risk=mean(row['risk'] for row in rows),
                                  brier_contribution=sum((row['risk'] - (outcome == 'harmful')) ** 2 for row in rows) / len(observations)))
        below = [row for row in observations if row['risk'] <= ALPHA]
        cases = len({row['case_id'] for row in observations})
        yield partition, list(deployment_rows(observations, below, cases, identity))


def report(certificate, centered, native, output):
    subsets, decisions = [], []
    for label, path in (('certificate', certificate), ('centered', centered), ('native', native)):
        audit, signed = read_archive(label, path)
        for portion, deployments in measurements(label, audit, signed):
            subsets.extend(portion)
            decisions.extend(deployments)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / 'risk-sign-components.csv', subsets)
    write_csv(output / 'risk-deployment-tail.csv', decisions)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ARCHIVES:
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    report(**vars(parser.parse_args()))
