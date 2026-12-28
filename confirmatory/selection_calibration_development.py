"""Compare candidate and dataset-level error allowances on disclosed offline studies."""

import argparse
from collections import defaultdict
from csv import DictReader
from hashlib import sha256
from io import TextIOWrapper
import json
from math import ceil, inf, isfinite
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

from confirmatory.report import qualify
from confirmatory.risk_tail_diagnostics import read_archive, select_displacement
from confirmatory.study import file_hash, write_csv
from frontier import ALPHA, MIN_GAIN


DEVELOPMENT_DIGESTS = {
    'certificate': '867c66e36ea978e8fc6a2a90910700664f6e4e2fea152e23d267a245c4ed82bd',
    'centered': 'c58897169d536eb0e5a8b67a01018323c8dc0e56fe1d0a8f3b7dc059af9d4af7',
    'native': '0a32fc8afc57c885711a609e5518fe3a9e0f3d44136e6ab27617b254f862ac6f',
}
SCORES = {
    'certificate': ('point_gain', 'error_budget'),
    'centered': ('audit_center_gain', 'audit_center'),
    'native': ('native_center_gain', 'native_center'),
}
METHODS = ('original_forecast', 'pooled_dataset_maximum', 'nomination_residual', 'worst_source_maximum')


def load_development(path, release):
    if file_hash(path) != DEVELOPMENT_DIGESTS[release]:
        raise ValueError(f'the development artifact changed in {release}')
    with ZipFile(path) as archive, archive.open('observations.csv') as source:
        rows = [row for row in DictReader(TextIOWrapper(source)) if row['method'] == 'audit']
    if any(row['split'] != 'development' for row in rows):
        raise ValueError('selection calibration requires the original development split')
    return rows


def frozen_centers(cache, assessment, point_field):
    """Recover the point forecast before its field was reused for the calibrated mean."""
    with ZipFile(assessment) as archive:
        expected_commit = json.loads(archive.read('manifest.json'))['commit']
    metadata = json.loads(cache.read_text())
    if len(metadata) != 12 or len({item['id'] for item in metadata.values()}) != 12:
        raise ValueError('every original frozen held-out shard is required')
    centers = {}
    for name, item in sorted(metadata.items()):
        path = Path(item['path'])
        if path.stat().st_size != item['bytes'] or file_hash(path) != item['sha256']:
            raise ValueError(f'an archived shard changed in {name}')
        with ZipFile(path) as archive:
            manifest = json.loads(archive.read('manifest.json'))
            freeze = archive.read('freeze.json')
            if manifest['commit'] != expected_commit or sha256(freeze).hexdigest() != manifest['frozen_sha256']:
                raise ValueError(f'the frozen manifest changed in {name}')
            validated = json.loads(freeze)
            if validated['split'] != 'heldout':
                raise ValueError(f'the frozen shard uses an unexpected split in {name}')
            for case in validated['cases']:
                member = f'{case}/candidates.json'
                payload = archive.read(f'frozen/{member}')
                if sha256(payload).hexdigest() != validated['files'][member]:
                    raise ValueError(f'the frozen candidate file changed in {case}')
                for candidate in json.loads(payload):
                    if candidate['method'] != 'audit':
                        continue
                    key = candidate['candidate_id']
                    if key in centers or candidate['case_id'] != case:
                        raise ValueError(f'the frozen candidate was duplicated or moved at {key}')
                    centers[key] = candidate
    if any(point_field not in row for row in centers.values()):
        raise ValueError('some frozen candidates lack their original point forecast')
    return centers


def proposal(row, point_field, predictor, frozen=None):
    scale = max(float(row['error_budget']), 1e-6)
    source = row if frozen is None else frozen
    identity = {key: row[key] for key in ('family', 'dataset_id', 'case_id', 'candidate_id')}
    if any(source[key] != value for key, value in identity.items()) or float(source['error_budget']) != float(row['error_budget']):
        raise ValueError(f'the archived outcome cannot be aligned to its frozen candidate {row["candidate_id"]}')
    point = float(source[point_field])
    return dict(**identity, raw_gain=float(row['raw_gain']), raw_mass=float(row['raw_mass']), point=point, scale=scale,
                residual=(point - float(row['raw_gain'])) / scale,
                predicted_mass=float(source['predicted_mass']), predicted_gain=point,
                original_risk=float(row[f'{predictor}_risk']) if row.get(f'{predictor}_risk') else None,
                original_gain=float(row[f'{predictor}_gain']) if row.get(f'{predictor}_gain') else None)


def dataset_maxima(rows):
    values = {}
    for row in rows:
        identity = row['family'], row['dataset_id']
        values[identity] = max(values.get(identity, -inf), row['residual'])
    return values


def nominate(rows):
    return select_displacement([row for row in rows if row['point'] >= MIN_GAIN])


def upper_quantile(values):
    ordered = sorted(values)
    rank = ceil((len(ordered) + 1) * (1. - ALPHA))
    if rank > len(ordered):
        return inf
    return max(0., ordered[rank - 1])


def calibration(rows):
    maxima = dataset_maxima(rows)
    nominations = dataset_maxima(nominate(rows))
    # A dataset that nominates no candidate needs no bound at the release decision.
    nominees = [nominations.get(identity, -inf) for identity in maxima]
    each_source = defaultdict(list)
    for (family, _), value in maxima.items():
        each_source[family].append(value)
    return dict(pooled_dataset_maximum=upper_quantile(maxima.values()), nomination_residual=upper_quantile(nominees),
                worst_source_maximum=max(map(upper_quantile, each_source.values()), default=inf)), each_source


def decisions(rows, method, allowance):
    if method == 'original_forecast':
        eligible = [row for row in rows if row['original_risk'] is not None
                    and qualify(row['original_risk'], row['original_gain'])]
        return select_displacement(eligible), None
    candidates = nominate(rows) if method == 'nomination_residual' else rows
    covered = dataset_maxima(candidates)
    datasets = {(row['family'], row['dataset_id']) for row in rows}
    coverage = sum(covered.get(identity, -inf) <= allowance for identity in datasets) / len(datasets)
    if not isfinite(allowance):
        return [], coverage
    eligible = [row for row in candidates if row['point'] - allowance * row['scale'] >= MIN_GAIN]
    return select_displacement(eligible), coverage


def report(release, development, assessment, output, frozen_sources=None):
    point_field, predictor = SCORES[release]
    train = [proposal(row, point_field, predictor) for row in load_development(development, release)]
    audit, _ = read_archive(release, assessment)
    if release == 'certificate':
        test = [proposal(row, point_field, predictor) for row in audit]
    else:
        if frozen_sources is None:
            raise ValueError('centered forecasts require the original frozen candidate shards')
        original = frozen_centers(frozen_sources, assessment, point_field)
        if set(original) != {row['candidate_id'] for row in audit}:
            raise ValueError('the original forecasts and signed audit outcomes have different rosters')
        test = [proposal(row, point_field, predictor, original[row['candidate_id']]) for row in audit]
    fit_sources, scores = [], []
    for family in sorted({row['family'] for row in test}):
        targets = [row for row in test if row['family'] == family]
        cases = len({row['case_id'] for row in targets})
        allowances, sources = calibration([row for row in train if row['family'] != family])
        for source, values in sorted(sources.items()):
            fit_sources.append(dict(release=release, family=family, source_family=source, source_datasets=len(values),
                                    maximum_residual_quantile=upper_quantile(values)))
        for method in METHODS:
            allowance = allowances.get(method)
            chosen, covered = decisions(targets, method, allowance)
            scores.append(dict(release=release, family=family, method=method, calibration_datasets=sum(map(len, sources.values())),
                               outcome_datasets=len({row['dataset_id'] for row in targets}), cases=cases,
                               allowance=allowance, dataset_measured_coverage=covered, deployments=len(chosen),
                               harmful=sum(row['raw_gain'] < 0. for row in chosen),
                               below_gain_target=sum(row['raw_gain'] < MIN_GAIN for row in chosen),
                               gain_per_case=sum(row['raw_gain'] for row in chosen) / cases,
                               displacement_per_case=sum(row['raw_mass'] for row in chosen) / cases,
                               conditional_gain=mean(row['raw_gain'] for row in chosen) if chosen else None))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / 'selection-risk-tail.csv', scores)
    write_csv(output / 'selection-risk-sources.csv', fit_sources)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--release', required=True, choices=SCORES)
    parser.add_argument('--development', required=True, type=Path)
    parser.add_argument('--assessment', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--frozen-sources', type=Path)
    report(**vars(parser.parse_args()))
