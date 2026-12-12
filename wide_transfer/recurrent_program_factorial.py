"""Test persistent public context and reference actions in recurrent programs."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from csv import DictReader
from itertools import product
from math import comb
from pathlib import Path
from statistics import mean
from unittest.mock import patch

from confirmatory.study import file_hash, read_json, write_csv, write_json
from wide_transfer import recurrent_option_panel, recurrent_prefix_choice_development as previous
from wide_transfer import recurrent_replication_panel, recurrent_screen_panel
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.guarded_transfer import OPERATIONAL
from wide_transfer.panel import REGIMES
from wide_transfer.recurrent_option_learning import REFERENCE_RESETS, discover
from wide_transfer.reset_receipt_development import authenticated_reset
from wide_transfer.scope_monitor_evaluation import LAWS
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.verify import ROOT


DRAWS = tuple(range(1849220, 1849232))
ROUNDS = 24
ARMS = ('pooled', 'context', 'reference_actions', 'context_and_reference_actions')
PANELS = dict(native_cooperative_pursuit=recurrent_replication_panel, compressor_surge=recurrent_replication_panel,
              latent_skill_retention=recurrent_replication_panel, intermittent_checkpoint=recurrent_screen_panel,
              latent_mosaic=recurrent_option_panel)
SOURCES = ('.github/workflows/wide-transfer-recurrent-program-factorial.yml',
           'WIDE_TRANSFER_RECURRENT_PROGRAM_FACTORIAL.md', 'wide_transfer/recurrent_program_factorial.py',
           'wide_transfer/recurrent_prefix_choice_development.py', 'wide_transfer/absolute_lease_audit.py',
           'wide_transfer/recurrent_option_learning.py', 'wide_transfer/reset_receipt_development.py',
           'wide_transfer/recurrent-replication-native-requirements.txt')
LOCK = ROOT / 'wide_transfer/recurrent-program-factorial-lock.json'


class ReferenceProgram(previous.Continuation):
    def action(self, context, remaining, abort=False):
        reference, age, _, program = context
        if abort:
            return self.fallback
        command = program[(age-1) % len(program)] if program else None
        return self.reference.action(reference, remaining) if command is None else command


def data(world, reference, choice, mode):
    actor = DeadlineController(ReferenceProgram(reference, choice))
    trial, raw, charge, verified = authenticated_reset(world, CheckedTrials(world), actor, mode, world.baseline,
                                                      lambda _: world.raw)
    if not trial.trace or trial.trace[0][2].done:
        raise ValueError('the public prefix must reach the decision before any program intervenes')
    prefix = trial.observation, trial.trace[0][2].observation
    return previous.Outcome(prefix, choice.select(prefix), raw), charge, verified


def case(identity):
    family, law, draw = identity
    panel = PANELS[family]
    seed = f'recurrent-program-factorial:{family}:{law}:{draw}'
    world = panel.Episodes(family, law, 0, f'discover:{seed}')
    try:
        capability = world.pressure_capability()
        catalogue, floor, cap = capability.catalogue, world.baseline, world.interface.horizon + 1
        width = panel.ceiling(family, law) - floor
        reference = DeadlineController(panel.reference(world))
        _, actions = discover(world, reference, capability, REFERENCE_RESETS * cap, floor, lambda _: world.raw)
        discovery_charge = world.spent
    finally:
        world.close()

    ordinary = ((), *((action,) for action in actions), *((a, b) for a, b in product(actions, repeat=2) if a != b))
    extended = (*ordinary, *((a, None) for a in actions), *((None, a) for a in actions))
    with patch.multiple(previous, data=data, ROUNDS=ROUNDS):
        (train, valid), source_charge = previous.source(panel, family, law, seed, extended, reference, catalogue.ordinary)
        simple = previous.choose(train, valid, ordinary, floor, width)[:2]
        wider = previous.choose(train, valid, extended, floor, width)[:2]
        assessed, records = {}, []
        for arm, choice in zip(ARMS, (*simple, *wider), strict=True):
            if choice not in assessed:
                status, approved, charge = previous.audit(panel, family, law, seed, choice, reference, catalogue, floor, cap)
                values = previous.score(panel, family, law, seed, choice, reference, catalogue)
                assessed[choice] = status, approved, charge, values
            status, approved, charge, values = assessed[choice]
            gain = OPERATIONAL * (mean(values) - floor) / width
            records.append(dict(family=family, law=law, draw=draw, arm=arm, context=choice.test,
                                otherwise=choice.otherwise, when=choice.when,
                                reference_action=None in choice.otherwise or None in choice.when,
                                source_charge=source_charge, discovery_charge=discovery_charge, audit_charge=charge,
                                status=status, approved=approved, gain=gain, certified_gain=gain if approved else 0.,
                                raw_losses=sum(value < floor for value in values), assessments=len(values)))
        return records


def manifest():
    panel_locks = [panel.lock() for panel in (recurrent_replication_panel, recurrent_screen_panel, recurrent_option_panel)]
    return dict(disclosed_panels=panel_locks, sources={name: file_hash(ROOT / name) for name in SOURCES})


def seal():
    if read_json(LOCK) != manifest():
        raise ValueError('the registered program comparison changed')
    return file_hash(LOCK)


def matrix():
    seal()
    return dict(include=[dict(family=family, law=law) for family, law in product(PANELS, LAWS)])


def generate(family, law, output, workers):
    signature = seal()
    if family not in PANELS or law not in LAWS:
        raise ValueError('use the sealed family and law roster')
    output.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = [row for matched in pool.map(case, product((family,), (law,), DRAWS), chunksize=2) for row in matched]
    path = output / f'{family}-{law}.csv'
    write_csv(path, rows)
    write_json(path.with_suffix('.json'), dict(lock=signature, sha256=file_hash(path), rows=len(rows)))


def sign_tail(values):
    positives = sum(value > 0. for value in values)
    count = positives + sum(value < 0. for value in values)
    return sum(comb(count, k) for k in range(positives, count + 1)) / 2**count


def aggregate(source, output):
    signature = seal()
    names = {f'{family}-{law}.csv': (family, law) for family, law in product(PANELS, LAWS)}
    paths = sorted(source.rglob('*.csv'))
    if len(paths) != len(names) or {path.name for path in paths} != names.keys():
        raise ValueError('the report requires every sealed family and law once')
    gains, cells, receipts = {}, [], []
    for path in paths:
        family, law = names[path.name]
        with path.open(newline='', encoding='utf-8') as stream:
            records = list(DictReader(stream))
        receipt = read_json(path.with_suffix('.json'))
        if receipt != dict(lock=signature, sha256=file_hash(path), rows=len(DRAWS) * len(ARMS)):
            raise ValueError(f'a development source changed for {path.name}')
        actual = tuple((row['family'], row['law'], int(row['draw']), row['arm']) for row in records)
        if actual != tuple(product((family,), (law,), DRAWS, ARMS)):
            raise ValueError(f'the development roster changed for {path.name}')
        for arm in ARMS:
            group = [row for row in records if row['arm'] == arm]
            values = [float(row['certified_gain']) for row in group]
            for draw, value in zip(DRAWS, values, strict=True):
                gains[family, law, arm, draw] = value
            cells.append(dict(family=family, law=law, arm=arm, draws=len(group), mean_certified_gain=mean(values),
                              active_context=sum(bool(row['context']) for row in group),
                              reference_action=sum(row['reference_action'] == 'True' for row in group),
                              approvals=sum(row['approved'] == 'True' for row in group),
                              raw_losses=sum(int(row['raw_losses']) for row in group),
                              approved_raw_losses=sum(int(row['raw_losses']) for row in group if row['approved'] == 'True'),
                              discovery_charge=mean(int(row['discovery_charge']) for row in group),
                              source_charge=mean(int(row['source_charge']) for row in group)))
        receipts.append(dict(family=family, law=law, **receipt))

    skill, combined = 'latent_skill_retention', ARMS[-1]
    effects = {}
    for other in ARMS[:-1]:
        contrasts = [mean(gains[skill, law, combined, draw] - gains[skill, law, other, draw] for law in REGIMES)
                     for draw in DRAWS]
        effects[other] = dict(mean=mean(contrasts), sign_p=sign_tail(contrasts))
    lowest = min(cell['mean_certified_gain'] for cell in cells if (cell['family'], cell['arm']) == (skill, combined)
                 and cell['law'] in REGIMES)
    losses = [(family, law) for family, law in product(PANELS, REGIMES) if family != skill and
              mean(gains[family, law, combined, draw] - gains[family, law, ARMS[0], draw] for draw in DRAWS) < -.025]
    raw = {arm: sum(cell['approved_raw_losses'] for cell in cells if cell['arm'] == arm) for arm in ARMS}
    passed = (lowest >= .80 and all(item['mean'] >= .10 and item['sign_p'] <= .05 / 3 for item in effects.values())
              and not losses and raw[combined] <= raw[ARMS[0]])
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / 'cells.csv', cells)
    write_csv(output / 'source-receipts.csv', receipts)
    write_json(output / 'verdict.json', dict(passed=passed, skill_lowest_ordinary_gain=lowest, skill_effects=effects,
                                           preservation_misses=losses, approved_raw_losses=raw))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='operation', required=True)
    commands.add_parser('matrix')
    generator = commands.add_parser('generate')
    generator.add_argument('--family', required=True)
    generator.add_argument('--law', required=True)
    generator.add_argument('--output', type=Path, required=True)
    generator.add_argument('--workers', type=int, default=2)
    reporter = commands.add_parser('assemble')
    reporter.add_argument('--source', type=Path, required=True)
    reporter.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.operation == 'matrix':
        print(json.dumps(matrix()))
    elif args.operation == 'generate':
        generate(args.family, args.law, args.output, args.workers)
    else:
        aggregate(args.source, args.output)
