"""Replay sealed map fits and measure what their first protected probes reveal."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
import gzip
import json
from pathlib import Path
from statistics import mean
from unittest.mock import patch

import numpy as np

from confirmatory.study import read_json, write_csv
from wide_transfer import return_map_transfer_external as design
from wide_transfer import return_map_transfer_portfolio as study


live = study.learner
maps = live.maps
SCREEN_RESETS = 24
SHORT_WIDTHS = 1, 2, 3, 4
ORDINARY = 'stationary', 'dynamics', 'objective', 'observation', 'actions'


def foreground(records, commands, floor):
    """Rank prefix representations independently of their test-fold predictions."""
    train, select, test = maps.FOLDS
    obs = [maps.evidence.words_and_commands(trial, include_terminal=True) for trial, _ in records]
    values = np.asarray([(gain-floor)/(1.-floor) for _, gain in records])
    ranked = []
    for width in SHORT_WIDTHS:
        features = np.asarray([maps.features(sample, commands, width) for sample in obs])
        model = maps.fit(features[train], values[train])
        error = float(np.square(maps.forecast(features[select], model) - values[select]).mean())
        ranked.append((error, width, model, features))
    _, width, model, features = min(ranked, key=lambda item: item[:2])
    test_error = float(np.square(maps.forecast(features[test], model) - values[test]).mean())
    constant_error = float(np.square(values[train].mean() - values[test]).mean())
    return dict(prefix_width=width, prefix_mean=float(values.mean()), prefix_max=float(values.max()),
                prefix_above_reference=int((values > .05).sum()),
                prefix_error_ratio=test_error/constant_error if constant_error > 1.e-12 else None)


def inspect_fit(panel, identity, namespace, expected=None):
    diagnostics = []
    original_discover, original_nominate = live.discover, maps.nominate

    def trace_fit(trials, reference, capability, seed, *, placebo, counts):
        report = dict(start=trials.world.spent)

        def trace_nomination(records, commands, floor):
            table, width, ratio = original_nominate(records, commands, floor)
            if len(records) >= SCREEN_RESETS:
                report.update(foreground(records[:SCREEN_RESETS], commands, floor))
            values = [gain for _, gain in records]
            report.update(fit_width=width, fit_error_ratio=ratio, forecast_nomination=bool(table),
                          mean_fit_gain=mean(values)-floor, positive_fit_count=sum(value>floor for value in values))
            return table, width, ratio

        with patch.object(maps, 'nominate', trace_nomination):
            proposed = original_discover(trials, reference, capability, seed, placebo=placebo, counts=counts)
        if trials.world.spent > report['start']:
            report.update(fit_charge=trials.world.spent-report['start'], protected_check_passed=bool(proposed))
            diagnostics.append(report)
        return proposed

    with patch.object(live, 'discover', trace_fit):
        row, counts = live.evaluate(panel, identity, study.PRIMARY, namespace=namespace)
    outcome, = row['arms'].values()
    if expected is not None:
        if row['switch'] != expected['switch'] or row['clocks'] != expected['clocks']:
            raise ValueError(f'the diagnostic moved a registered clock for {identity}')
        replay = json.loads(json.dumps(dict(outcome, return_map_evidence=counts), sort_keys=True, allow_nan=False))
        if replay != expected['arms'][study.PRIMARY]:
            raise ValueError(f'the diagnostic changed recorded actions or releases for {identity}')
    family, law, draw = identity
    return [dict(family=family, law=law, draw=draw, active_by_final=outcome['scores']['final']['active'],
                 policy_gain=outcome['scores']['final']['gain'], **report) for report in diagnostics]


def signed_case(expected):
    identity = expected['family'], expected['law'], expected['draw']
    return inspect_fit(design, identity, study.NAMESPACE, expected)


def signed_roster(root, per_law):
    proof = read_json(root / 'verification.json')
    if proof['byte_exact'] != proof['histories'] or proof['registration'] != design.lock():
        raise ValueError('require the verified preceding holdout')
    draws = frozenset(design.study.DRAWS[:per_law])
    rows = defaultdict(list)
    for path in sorted((root / 'source').glob('*.jsonl.gz')):
        with gzip.open(path, 'rt', encoding='utf-8') as stream:
            for line in stream:
                if line:
                    row = json.loads(line)
                    if row['draw'] in draws and row['family'] in design.NOMINATIONS and row['law'] in ORDINARY:
                        rows[row['family'], row['law']].append(row)
    if len(rows) != 20 or any({row['draw'] for row in batch} != draws for batch in rows.values()):
        raise ValueError('include a fixed matched draw prefix from every ordinary law')
    return [row for batch in rows.values() for row in sorted(batch, key=lambda item: item['draw'])]


def disclosed_case(identity):
    prior = live.recent if identity[0] in live.recent.NOMINATIONS else design
    return inspect_fit(prior, identity, 'disclosed-decision-informed-return-probe')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    scope = parser.add_mutually_exclusive_group(required=True)
    scope.add_argument('--verified', type=Path)
    scope.add_argument('--fresh-first-draw', type=int)
    parser.add_argument('--draws', type=int, default=8)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.verified:
        roster, run = signed_roster(args.verified, args.draws), signed_case
    else:
        from itertools import product

        families = live.recent.tasks.WAVE, *design.NOMINATIONS
        roster = product(families, ORDINARY, range(args.fresh_first_draw, args.fresh_first_draw+args.draws))
        run = disclosed_case
    with ProcessPoolExecutor(max_workers=4) as pool:
        write_csv(args.output, [record for batch in pool.map(run, roster) for record in batch])
