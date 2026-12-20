"""Compare first-assignment credit with repeated-command credit on matched logs."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path
from statistics import mean
import sys
from unittest.mock import patch

from confirmatory.study import file_hash, read_json, write_json
from wide_transfer import first_assignment_return_fit as corrected
from wide_transfer import live_replicated_scope_transfer_external as external
from wide_transfer import local_scope_observation_support as support
from wide_transfer import local_scope_replicated_reading_support as expanded
from wide_transfer import verify_local_scope_observation_support as verification


BASE = 'local-scope-first-assignment-credit'
LOCK = support.ROOT / f'wide_transfer/{BASE}-lock.json'
CASES = (support.NATIVE, (support.design.tasks.CHANNEL, 'observation'),
         (external.tasks.SNAP, 'dynamics'), (external.tasks.TRACK, 'observation'))
DRAWS, RESERVED = range(2318300, 2318556), 2318299
SHARDS, FIT, ASSESS = support.SHARDS, support.FIT, support.ASSESS
MEASURES = 'repeated_credit', 'first_assignment_credit', 'paired_lift', 'teacher', 'guarded_witness', 'full_witness'
TAIL = .05 / (2 * (len(CASES) * len(MEASURES) + 1))
SOURCES = (
    'WIDE_TRANSFER_LOCAL_SCOPE_FIRST_ASSIGNMENT_CREDIT.md',
    f'.github/workflows/wide-transfer-{BASE}.yml',
    'wide_transfer/local_scope_first_assignment_credit.py',
    'wide_transfer/first_assignment_return_fit.py',
    'wide_transfer/repeated_assignment_credit.py',
    'wide_transfer/verify_local_scope_observation_support.py',
    'wide_transfer/live-replicated-scope-transfer-external-verification.json',
    'wide_transfer/local-scope-replicated-reading-support-verification.json',
)
prior = support.prior


def repeat_fraction(history, allowed):
    observations, actions, _ = history
    contexts = [(observations[age], observations[age - 1] if age else None)
                for age, action in enumerate(actions) if action in allowed]
    return 1. - len(set(contexts)) / len(contexts)


def measure(identity):
    family, law, draw = identity
    panel = external if family in external.NOMINATIONS else support.design
    original = prior.collect
    stored = {}

    def collect(task, regime, stream, count, actor):
        if stream.endswith(':fit'):
            key = task, regime, stream, count
            if key not in stored:
                stored[key] = original(task, regime, stream, count, actor)
            return stored[key]
        return original(task, regime, stream, count, actor)

    with (patch.object(support, 'design', panel),
          patch.multiple(prior, collect=collect, capacity=expanded.expanded_capacity)):
        old = support.measure(identity)
        with patch.object(prior.model, 'fit_returns', corrected.fit_returns):
            new = support.measure(identity)
    if (len(stored) != 1 or old['fit_charge'] != new['fit_charge'] or old['vocabulary'] != new['vocabulary']
            or any(old['gains'][arm] != new['gains'][arm] for arm in support.ARMS if arm != support.TERMINAL)):
        raise ValueError('the matched score intervention must preserve the data, vocabulary and witness paths')
    (episodes, commands, _), _ = next(iter(stored.values()))
    allowed = set(commands)
    return dict(family=family, law=law, draw=draw, repeated_credit=old, first_assignment=new,
                repeat_fraction=mean(repeat_fraction(episode, allowed) for episode in episodes))


def evaluate(identities, workers):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(measure, identities))


def statistics(row):
    control = row['repeated_credit']['gains']
    candidate = row['first_assignment']['gains']
    return dict(repeated_credit=control[support.TERMINAL], first_assignment_credit=candidate[support.TERMINAL],
                paired_lift=candidate[support.TERMINAL] - control[support.TERMINAL],
                teacher=candidate[support.TAUGHT], guarded_witness=candidate[support.GUARDED],
                full_witness=candidate[support.WITNESS])


def summarize(rows):
    cells, lifts = [], {}
    with patch.object(support, 'TAIL', TAIL):
        for family, law in CASES:
            group = [row for row in rows if (row['family'], row['law']) == (family, law)]
            if [row['draw'] for row in group] != list(DRAWS):
                raise ValueError('require the entire registered fresh paired roster')
            estimates = [statistics(row) for row in group]
            lifts[family] = [row['paired_lift'] for row in estimates]
            repeat = mean(row['repeat_fraction'] for row in group)
            readings = mean(len(row['first_assignment']['vocabulary']) for row in group)
            for name in MEASURES:
                bounds = support.interval([value[name] for value in estimates], low=-1. if name == 'paired_lift' else 0.)
                cells.append(dict(family=family, law=law, measure=name, draws=len(group), repeat_fraction=repeat,
                                  retained_readings=readings, tail=TAIL, **bounds))
        high, low = support.NATIVE[0], support.design.tasks.CHANNEL
        difference = [(first - second) / 2. for first, second in zip(lifts[high], lifts[low], strict=True)]
        bounds = {key: 2. * value for key, value in support.interval(difference, low=-1.).items()}
        cells.append(dict(family='garnet_minus_packet', law='cross_case', measure='paired_lift_difference',
                          draws=len(DRAWS), tail=TAIL, **bounds))
    return cells


def verdict(cells):
    results = {}
    for family, law in CASES:
        metrics = {cell['measure']: cell['lower'] for cell in cells if cell['family'] == family}
        results[family] = dict(law=law, terminal_80=metrics['first_assignment_credit'] >= .80,
                               lift_5=metrics['paired_lift'] >= .05, witness_80=metrics['guarded_witness'] >= .80,
                               headroom_95=metrics['full_witness'] >= .95)
    contrast, = (cell for cell in cells if cell['measure'] == 'paired_lift_difference')
    return dict(cases=results, garnet_lift_over_packet=contrast['lower'] >= .05,
                passed=sum(row['terminal_80'] and row['lift_5'] for row in results.values()) >= 2)


def manifest(engineering, *, parent):
    latest = read_json(support.ROOT / 'wide_transfer/live-replicated-scope-transfer-external-verification.json')
    if (latest['registration'] != external.lock() or latest['matched_draws'] != 30720
            or latest['byte_exact'] != latest['histories']):
        raise ValueError('the disclosed live failure must have an independently verified report')
    return dict(parent=parent, live_report=latest['report_sha256'], sources={path: file_hash(support.ROOT / path) for path in SOURCES},
                first_draw=DRAWS.start, last_draw=DRAWS.stop - 1, reserved=RESERVED, shards=SHARDS,
                fit=FIT, assess=ASSESS, engineering=engineering)


def engineering(output, workers, register):
    corrected.engineering()
    rows = evaluate([(*case, RESERVED) for case in CASES], workers)
    if len(rows) != len(CASES) or not all(0. <= row['repeat_fraction'] < 1. for row in rows):
        raise ValueError('require a matched call through the first-assignment fit on every reserved family')
    write_json(output, rows)
    digest = file_hash(output)
    if register:
        write_json(LOCK, support.manifest(digest))
    elif digest != read_json(LOCK)['engineering']:
        raise ValueError('the hosted fitting decisions differ from the sealed engineering fixture')


def registration():
    with expanded.registration():
        parent = support.seal()
    return patch.multiple(support, BASE=BASE, CASES=CASES, DRAW_IDS=DRAWS, RESERVED=RESERVED, LOCK=LOCK,
                          evaluate=evaluate, engineering=engineering, summarize=summarize, verdict=verdict,
                          manifest=partial(manifest, parent=parent))


def verify_artifacts():
    cli = argparse.ArgumentParser(description=verification.__doc__)
    cli.add_argument('--artifacts', type=Path, required=True)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--workers', type=int, default=4)
    args = cli.parse_args(sys.argv[2:])
    with patch.multiple(verification, ENGINEERING=f'{BASE}-engineering', REPORT=f'{BASE}-report'):
        result = verification.verify(read_json(args.artifacts), args.output, args.workers)
    print(json.dumps(result, sort_keys=True))


if __name__ == '__main__':
    with registration():
        if len(sys.argv) > 1 and sys.argv[1] == 'verify':
            verify_artifacts()
        else:
            support.main()
