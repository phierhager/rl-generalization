"""Test a reading guard that expands where independent training episodes agree on coverage."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path
from statistics import mean
import sys
from unittest.mock import patch

from confirmatory.study import file_hash, read_json, write_json
from wide_transfer import local_scope_observation_support as support
from wide_transfer import verify_local_scope_observation_support as verification


BASE = 'local-scope-replicated-reading-support'
WORKFLOW = f'.github/workflows/wide-transfer-{BASE}.yml'
LOCK = support.ROOT / f'wide_transfer/{BASE}-lock.json'
SOURCE_FILES = (
    'WIDE_TRANSFER_LOCAL_SCOPE_REPLICATED_READING_SUPPORT.md', WORKFLOW,
    'wide_transfer/local_scope_replicated_reading_support.py',
    'wide_transfer/local-scope-observation-support-lock.json',
    'wide_transfer/local-scope-observation-support-verification.json',
    'wide_transfer/verify_local_scope_observation_support.py',
)
CASES, NATIVE, SHARDS = support.CASES, support.NATIVE, support.SHARDS
DRAWS, RESERVED = range(2316900, 2317156), 2316899
MIN_EPISODES, LIFT = 2, .10
MEASURES = ('fixed_terminal', 'replicated_terminal', 'terminal_lift', 'fixed_witness', 'replicated_witness',
            'witness_lift', 'replicated_teacher', 'teacher_lift', 'full_witness')
EXACT_MEASURES = 'fixed_exact', 'replicated_exact', 'exact_lift'
TAIL = .05 / (2 * (len(CASES) * len(MEASURES) + len(EXACT_MEASURES)))
prior, old_capacity = support.prior, support.prior.capacity
prior_seal, original_main = support.seal, support.main


def recurring_words(data):
    midpoint = len(data) // 2

    def recurrence(fold):
        counts = Counter(word for observations, actions, _ in fold for word in set(observations[:len(actions)]))
        return {word for word, count in counts.items() if count >= MIN_EPISODES}

    return recurrence(data[:midpoint]) & recurrence(data[midpoint:])


def expanded_capacity(data, commands, task, law, horizon, vocabulary, *, labels):
    with patch.object(prior.model, 'LIMIT', vocabulary):
        existing = prior.model.public_features(data).labels
    additional = sorted(recurring_words(data).difference(existing))
    retained = dict(existing)
    retained.update({word: len(existing) + index for index, word in enumerate(additional)})
    with patch.object(prior.model, 'public_features', lambda _: prior.model.PublicFeatures(retained)):
        return old_capacity(data, commands, task, law, horizon, vocabulary, labels=labels)


def measure(identity):
    original_collect = prior.collect
    fit_data = {}

    def collect(family, law, stream, count, actor):
        if stream.endswith(':fit'):
            key = family, law, stream, count
            if key not in fit_data:
                fit_data[key] = original_collect(family, law, stream, count, actor)
            return fit_data[key]
        return original_collect(family, law, stream, count, actor)

    with patch.object(prior, 'collect', collect):
        fixed = support.measure(identity)
        with patch.object(prior, 'capacity', expanded_capacity):
            expanded = support.measure(identity)
    if (set(fixed['vocabulary']) - set(expanded['vocabulary']) or len(fit_data) != 1
            or fixed['gains'][support.WITNESS] != expanded['gains'][support.WITNESS]):
        raise ValueError('only the observation support may change within a matched draw')
    family, law, draw = identity
    return dict(family=family, law=law, draw=draw, fixed=fixed, replicated=expanded)


def evaluate(identities, workers):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(measure, identities))


def contrasts(row):
    fixed, replicated = row['fixed'], row['replicated']
    f, r = fixed['gains'], replicated['gains']
    stats = dict(fixed_terminal=f[support.TERMINAL], replicated_terminal=r[support.TERMINAL],
                 terminal_lift=r[support.TERMINAL] - f[support.TERMINAL], fixed_witness=f[support.GUARDED],
                 replicated_witness=r[support.GUARDED], witness_lift=r[support.GUARDED] - f[support.GUARDED],
                 replicated_teacher=r[support.TAUGHT], teacher_lift=r[support.TAUGHT] - r[support.TERMINAL],
                 full_witness=r[support.WITNESS])
    if (row['family'], row['law']) == NATIVE:
        a, b = fixed['exact_restricted_gain'], replicated['exact_restricted_gain']
        if b + 1.e-12 < a:
            raise ValueError('enlarging exact feasible action support must preserve every fixed-guard policy')
        stats.update(fixed_exact=a, replicated_exact=b, exact_lift=b-a)
    return stats


def summarize(rows):
    cells = []
    for family, law in CASES:
        group = [row for row in rows if (row['family'], row['law']) == (family, law)]
        if [row['draw'] for row in group] != list(DRAWS):
            raise ValueError('summary requires the full fresh paired cohort')
        measures = [contrasts(row) for row in group]
        labels = mean(len(row['replicated']['vocabulary']) for row in group)
        fit_cost = mean(row['replicated']['fit_charge'] for row in group)
        with patch.object(support, 'TAIL', TAIL):
            for name in measures[0]:
                low = -1. if name in ('terminal_lift', 'witness_lift', 'teacher_lift') else 0.
                values = support.interval([record[name] for record in measures], low=low)
                cells.append(dict(family=family, law=law, evidence=name, draws=len(group),
                                  mean_replicated_readings=labels, mean_fit_interactions=fit_cost, tail=TAIL, **values))
    return cells


def verdict(cells):
    outcomes = {}
    for family, law in CASES:
        bounds = {row['evidence']: row['lower'] for row in cells if (row['family'], row['law']) == (family, law)}
        outcomes[family] = dict(law=law, terminal_80=bounds['replicated_terminal'] >= .80,
                                terminal_lift=bounds['terminal_lift'] >= LIFT,
                                scoped_witness_80=bounds['replicated_witness'] >= .80,
                                witness_lift=bounds['witness_lift'] >= LIFT,
                                teacher_lift=bounds['teacher_lift'] >= .05,
                                headroom=bounds['full_witness'] >= .95)
        if (family, law) == NATIVE:
            outcomes[family]['exact_replicated_80'] = bounds['replicated_exact'] >= .80
    return dict(cases=outcomes, passed=sum(row['terminal_80'] and row['terminal_lift']
                                          for row in outcomes.values()) >= 2)


def manifest(engineering, *, parent):
    return dict(parent=parent, sources={name: file_hash(support.ROOT / name) for name in SOURCE_FILES},
                first_draw=DRAWS.start, last_draw=DRAWS.stop - 1, reserved=RESERVED, shards=SHARDS,
                min_episodes=MIN_EPISODES, engineering=engineering)


def engineering(output, workers, register):
    rows = evaluate([(*case, RESERVED) for case in CASES], workers)
    for row in rows:
        contrasts(row)
        if len(row['fixed']['vocabulary']) != support.WIDTH:
            raise ValueError('engineering requires the original fixed-width vocabulary')
    write_json(output, rows)
    digest = file_hash(output)
    if register:
        write_json(LOCK, support.manifest(digest))
    elif digest != read_json(LOCK)['engineering']:
        raise ValueError('the hosted engineering identity differs from the registered fixture')


def registration():
    return patch.multiple(support, BASE=BASE, DRAW_IDS=DRAWS, RESERVED=RESERVED, LOCK=LOCK,
                          evaluate=evaluate, engineering=engineering, summarize=summarize, verdict=verdict,
                          manifest=partial(manifest, parent=prior_seal()))


def verify_artifacts():
    parser = argparse.ArgumentParser(description=verification.__doc__)
    parser.add_argument('--artifacts', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args(sys.argv[2:])
    with patch.multiple(verification, ENGINEERING=f'{BASE}-engineering', REPORT=f'{BASE}-report'):
        result = verification.verify(read_json(args.artifacts), args.output, args.workers)
    print(json.dumps(result, sort_keys=True))


if __name__ == '__main__':
    with registration():
        if len(sys.argv) > 1 and sys.argv[1] == 'verify':
            verify_artifacts()
        else:
            original_main()
