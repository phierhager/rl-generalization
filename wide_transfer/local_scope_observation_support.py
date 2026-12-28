"""Measure the decision gain available under a fixed observation guard."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from itertools import product
import json
from math import exp
from pathlib import Path
from statistics import mean
from unittest.mock import patch

from confirmatory.study import file_hash, read_json, write_csv, write_json
from online_split_audit import lower_mean
from wide_transfer import checked_representation_local_guard as guarded
from wide_transfer import checked_representation_teacher_capacity_development as prior
from wide_transfer import live_local_scope_transfer_external as design
from wide_transfer import live_local_scope_transfer_external_native as garnet
from wide_transfer import repeated_history_assignment_development as exploration
from wide_transfer.scope_monitor_tasks import KEEP
from wide_transfer.verify import ROOT


BASE = 'local-scope-observation-support'
WORKFLOW = f'.github/workflows/wide-transfer-{BASE}.yml'
LOCK = ROOT / f'wide_transfer/{BASE}-lock.json'
NATIVE = design.tasks.NATIVE, 'actions'
CASES = (NATIVE, (design.tasks.MAGNET, 'dynamics'), (design.tasks.CHANNEL, 'observation'))
DRAW_IDS = range(2316700, 2316828)
RESERVED, SHARDS = 2316699, 8
FIT, ASSESS, WIDTH = prior.FIT, 64, prior.WIDER
TERMINAL, TAUGHT, GUARDED, WITNESS = ARMS = 'terminal_return', 'teacher_labels', 'guarded_witness', 'full_witness'
SOURCE_FILES = (
    'WIDE_TRANSFER_LOCAL_SCOPE_OBSERVATION_SUPPORT.md', WORKFLOW,
    'wide_transfer/local_scope_observation_support.py',
    'wide_transfer/checked_representation_local_guard.py',
    'wide_transfer/checked_representation_teacher_capacity_development.py',
    'wide_transfer/history_return_teacher_diagnostic.py',
    'wide_transfer/history_return_contrast_development.py',
    'wide_transfer/history_return_live_development.py',
    'wide_transfer/repeated_history_assignment_development.py',
    'wide_transfer/first_disagreement_comparison.py',
    'wide_transfer/guarded-native-requirements.txt',
    'online_split_audit.py',
)
CONTRASTS = {
    'witness_loss_under_guard': (WITNESS, GUARDED),
    'teacher_lift': (TAUGHT, TERMINAL),
    'guarded_witness_minus_teacher': (GUARDED, TAUGHT),
}
ERROR, TARGET, LIFT, WITNESS_TARGET = .05, .80, .05, .95
TAIL = ERROR / (2 * (len(CASES) * (len(ARMS) + len(CONTRASTS)) + 2))


@cache
def garnet_transitions():
    # OpenSpiel's Garnet transition kernel depends on position and the last
    # native action. Time and population enter the registered credit via Q.
    roots = [garnet.game().new_initial_state().child(pos) for pos in range(garnet.STATES)]
    result = []
    for root in roots:
        decisions = []
        for action in range(len(garnet.COMMANDS)):
            chance = root.child(action)
            decisions.append(tuple((garnet.position(garnet.advance(chance, event, 0, 0, 'actions')), probability)
                                   for event, probability in garnet.chance_edges(chance, 'actions')))
        result.append(tuple(decisions))
    return tuple(result)


def garnet_gain(known):
    """Solve the registered native credit objective with KEEP outside the vocabulary."""
    transitions = garnet_transitions()
    starts = []
    for profile in range(garnet.PROFILES):
        values = garnet.optimal_values(profile, 'actions')
        continuation = dict.fromkeys(range(garnet.STATES), 0.)
        for turn in range(garnet.TURNS - 2, -1, -1):
            returns = {}
            for pos in range(garnet.STATES):
                if (turn, pos) not in values:
                    continue
                choices = values[turn, pos]
                code = 1 + (profile * garnet.TURNS + turn) * garnet.STATES + pos
                future = [sum(probability * continuation[destination] for destination, probability in edges)
                          for edges in transitions[pos]]
                decline = future[0]
                returns[pos] = (max(decline, *(score + .992 * exp(-3. * (max(choices) - value))
                                               for score, value in zip(future, choices, strict=True)))
                                if known is None or code in known else decline)
            continuation = returns
        starts.extend(continuation.values())
    native = garnet.NativePopulationResponse
    return mean(starts) / (garnet.TURNS - 1) * native.width / (native.ceiling - native.baseline)


def measure(identity):
    family, law, draw = identity
    task = design.TASKS[family]
    seed = f'{BASE}:{family}:{law}:{draw}'
    floor, span = task.baseline, task.ceiling - task.baseline

    def scout(_, commands, fallback):
        return exploration.Repeated(commands, fallback, f'{seed}:fit-actions')

    with patch.object(prior, 'panel', design):
        (logged, commands, horizon), fit_charge = prior.collect(family, law, f'{seed}:fit', FIT, scout)
        features, weights = prior.capacity(logged, commands, task, law, horizon, WIDTH, labels=False)
        taught, teaching_weights = prior.capacity(logged, commands, task, law, horizon, WIDTH, labels=True)
        if features.labels != taught.labels or KEEP not in commands or horizon != task.horizon:
            raise ValueError('the feedback intervention must preserve the fitted vocabulary and action interface')
        known = features.labels
        results, charges, positives = {}, {}, {}
        for arm in ARMS:
            def actor(world, available, fallback):
                if available != commands:
                    raise ValueError('fit and assessment require the same command interface')
                public = design.witness(world, law)
                if arm == WITNESS:
                    return public
                active = (public if arm == GUARDED else prior.live.CheckedPolicy(
                    features, weights if arm == TERMINAL else teaching_weights, commands, fallback, prior.model.HISTORY))
                return guarded.Guard(active, design.reference(world), known, local=True)

            (trials, _, _), charge = prior.collect(family, law, f'{seed}:assessment', ASSESS, actor)
            if (sum(len(pressed) + 1 for _, pressed, _ in trials) != charge
                    or any(not floor <= raw <= task.ceiling for _, _, raw in trials)):
                raise ValueError('all assessments must reconcile protected interaction and return bounds')
            results[arm] = mean((raw - floor) / span for _, _, raw in trials)
            charges[arm] = charge
            positives[arm] = sum(raw > floor for _, _, raw in trials)
    if sum(len(pressed) + 1 for _, pressed, _ in logged) != fit_charge:
        raise ValueError('the training episodes must reconcile the protected interaction charges')
    native = (family, law) == NATIVE
    return dict(family=family, law=law, draw=draw, vocabulary=sorted(known), fit_charge=fit_charge,
                fit_gain=mean((raw - floor) / span for _, _, raw in logged), gains=results,
                assessment_charge=charges, positive_resets=positives,
                exact_restricted_gain=garnet_gain(known) if native else None,
                exact_unrestricted_gain=garnet_gain(None) if native else None)


def interval(values, low=0.):
    width = 1. - low
    scaled = [(value - low) / width for value in values]
    if any(not 0. <= value <= 1. for value in scaled):
        raise ValueError('all registered statistics have bounded support')
    return dict(mean=mean(values), lower=low + width * lower_mean(scaled, TAIL),
                upper=1. - width * lower_mean([1. - value for value in scaled], TAIL))


def summarize(rows):
    output = []
    for family, law in CASES:
        group = [row for row in rows if (row['family'], row['law']) == (family, law)]
        if [row['draw'] for row in group] != list(DRAW_IDS):
            raise ValueError('the report requires every prespecified draw exactly once')
        gains = [row['gains'] for row in group]
        cells = {arm: interval([gain[arm] for gain in gains]) for arm in ARMS}
        cells.update({label: interval([gain[first] - gain[second] for gain in gains], low=-1.)
                      for label, (first, second) in CONTRASTS.items()})
        if (family, law) == NATIVE:
            for name in ('exact_restricted_gain', 'exact_unrestricted_gain'):
                cells[name] = interval([row[name] for row in group])
        for evidence, bounds in cells.items():
            output.append(dict(family=family, law=law, evidence=evidence, draws=len(group),
                               fit_resets=FIT, assessment_resets=ASSESS, tail=TAIL, **bounds))
    return output


def verdict(cells):
    out = {}
    for family, law in CASES:
        rows = {row['evidence']: row for row in cells if (row['family'], row['law']) == (family, law)}
        out[family] = dict(law=law, headroom=rows[WITNESS]['lower'] >= WITNESS_TARGET,
                           feasible_80=rows[GUARDED]['lower'] >= TARGET,
                           witness_guard_loss=rows['witness_loss_under_guard']['lower'] >= LIFT,
                           teacher_lift=rows['teacher_lift']['lower'] >= LIFT)
        if (family, law) == NATIVE:
            exact = rows['exact_restricted_gain']
            out[family].update(exact_feasible_80=exact['lower'] >= TARGET,
                               exact_limit_below_80=exact['upper'] < TARGET and out[family]['headroom'])
    return out


def manifest(engineering):
    return dict(prior=design.lock(), first_draw=DRAW_IDS.start, last_draw=DRAW_IDS.stop - 1,
                reserved=RESERVED, shards=SHARDS, fit=FIT, assess=ASSESS, width=WIDTH,
                sources={name: file_hash(ROOT / name) for name in SOURCE_FILES}, engineering=engineering)


def seal():
    receipt = read_json(LOCK)
    if receipt != manifest(receipt['engineering']):
        raise ValueError('the observation-support comparison changed after registration')
    return file_hash(LOCK)


def receipt(path):
    directory = read_json(path)
    rows = directory['rows']
    identities = [(row['family'], row['law'], row['draw']) for row in rows]
    expected = roster(directory['family'], directory['law'], directory['shard'])
    if identities != expected or directory['registration'] != seal():
        raise ValueError(f'{path.name} has a mismatched source registration or draw roster')
    if path.name != source_name(*identities[0][:2], directory['shard']):
        raise ValueError(f'{path.name} has a mismatched artifact filename')
    return rows


def roster(family, law, shard):
    if (family, law) not in CASES or not 0 <= shard < SHARDS:
        raise ValueError('select a registered family, law and shard')
    return [(family, law, draw) for draw in DRAW_IDS[shard::SHARDS]]


def source_name(family, law, shard):
    return f'{family}-{law}-{shard}.json'


def ordered(rows):
    return sorted(rows, key=lambda row: (row['family'], row['law'], row['draw']))


def evaluate(identities, workers):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(measure, identities))


def engineering(output, workers, register):
    rows = evaluate([(family, law, RESERVED) for family, law in CASES], workers)
    native = rows[0]
    if (not all(len(row['vocabulary']) == WIDTH for row in rows)
            or abs(native['exact_unrestricted_gain'] - .992) > 1.e-12
            or garnet_gain(set()) != 0.):
        raise ValueError('engineering requires the wide guard and the exact zero and full native support controls')
    write_json(output, rows)
    digest = file_hash(output)
    if register:
        write_json(LOCK, manifest(digest))
    elif digest != read_json(LOCK)['engineering']:
        raise ValueError('the hosted engineering replay differs from the registered local fixture')


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest='command', required=True)
    sub.add_parser('matrix')
    sub.add_parser('seal')
    check = sub.add_parser('engineering')
    check.add_argument('--register', action='store_true')
    check.add_argument('--output', type=Path, required=True)
    check.add_argument('--workers', type=int, default=2)
    run = sub.add_parser('generate')
    run.add_argument('--family', required=True)
    run.add_argument('--law', required=True)
    run.add_argument('--shard', type=int, required=True)
    run.add_argument('--output', type=Path, required=True)
    run.add_argument('--workers', type=int, default=2)
    report = sub.add_parser('assemble')
    report.add_argument('--source', type=Path, required=True)
    report.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    if args.command == 'matrix':
        seal()
        print(json.dumps([dict(task=family, law=law, shard=shard)
                          for (family, law), shard in product(CASES, range(SHARDS))]))
    elif args.command == 'seal':
        print(seal())
    elif args.command == 'engineering':
        engineering(args.output, args.workers, args.register)
    elif args.command == 'generate':
        registration = seal()
        rows = evaluate(roster(args.family, args.law, args.shard), args.workers)
        args.output.mkdir(parents=True, exist_ok=True)
        write_json(args.output / source_name(args.family, args.law, args.shard),
                   dict(family=args.family, law=args.law, shard=args.shard, registration=registration, rows=rows))
    else:
        sources = sorted(args.source.rglob('*.json'))
        if len(sources) != len(CASES) * SHARDS or len({path.name for path in sources}) != len(sources):
            raise ValueError('the report requires one source per registered shard')
        rows = ordered([row for path in sources for row in receipt(path)])
        cells = summarize(rows)
        args.output.mkdir(parents=True, exist_ok=True)
        write_csv(args.output / 'cells.csv', cells)
        write_json(args.output / 'verdict.json', verdict(cells))
        write_json(args.output / 'source-receipts.json', {path.name: file_hash(path) for path in sources})


if __name__ == '__main__':
    main()
