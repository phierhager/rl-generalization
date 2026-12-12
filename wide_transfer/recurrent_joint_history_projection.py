"""Test whether a joint early and late representation can express a useful controller."""

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from csv import DictReader
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean
from unittest.mock import patch

from confirmatory.study import file_hash, read_json, write_csv, write_json
from wide_transfer import recurrent_context_transfer_panel as context
from wide_transfer import recurrent_feedback_transfer_panel as feedback
from wide_transfer import recurrent_pressure_admission_development as admission
from wide_transfer import recurrent_replication_panel as replication
from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.guarded_transfer import OPERATIONAL
from wide_transfer.panel import REGIMES
from wide_transfer.recurrent_context_support import supported_split
from wide_transfer.recurrent_failure_budget_development import pressure
from wide_transfer.recurrent_program_factorial import sign_tail
from wide_transfer.recurrent_screen_evaluation import INTERVALS
from wide_transfer.reset_receipt_development import authenticated_reset
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.triggered_audit_transfer import ASSESSMENT_RESETS
from wide_transfer.verify import ROOT


ARMS = 'early_only', 'late_only', 'shuffled_history', 'joint_history'
DRAWS = tuple(range(1850460, 1850472))
FIT, CHECK = 32, 32
TARGET = 'latent_laminate_curing'
PANELS = {TARGET: feedback, 'cable_tension': feedback, 'latent_archive_restoration': context,
          'latent_skill_retention': replication}
LOCK = ROOT/'wide_transfer'/'recurrent-joint-history-projection-lock.json'
SOURCES = ('.github/workflows/wide-transfer-recurrent-joint-history-projection.yml',
           'WIDE_TRANSFER_RECURRENT_JOINT_HISTORY_PROJECTION.md', 'wide_transfer/recurrent_joint_history_projection.py',
           'wide_transfer/recurrent-feedback-transfer-panel-verdict.json',
           'wide_transfer/recurrent_context_support.py', 'wide_transfer/recurrent_pressure_admission_development.py',
           'wide_transfer/recurrent_failure_budget_development.py', 'wide_transfer/recurrent_program_factorial.py',
           'wide_transfer/recurrent_screen_evaluation.py', 'wide_transfer/reset_receipt_development.py')


def trace(sample):
    initial, history = sample.observations
    actions, following = zip(*history, strict=True)
    return (initial, *following), actions


def branch(prefix, test):
    return test is not None and prefix[test[0]] == test[1]


def signature(arm, age, state, early):
    if arm == ARMS[0]:
        return age % 2, early
    if arm == ARMS[1]:
        return age % 2, state
    return age % 2, state, early


def labels(episodes, arm, test, seed):
    contexts = [branch(readings[:2], test) for readings, _ in episodes]
    if arm == 'shuffled_history':
        Random(seed).shuffle(contexts)
    outcomes = defaultdict(Counter)
    for early, (readings, chosen) in zip(contexts, episodes, strict=True):
        for age, action in enumerate(chosen):
            if age:
                outcomes[signature(arm, age, readings[age], early)][action] += 1
    return outcomes


def project(training, validation, test, arm, seed):
    train = labels(training, arm, test, f'shuffled-train:{seed}')
    check = labels(validation, arm, test, f'shuffled-check:{seed}')
    rules = {}
    for key, counts in train.items():
        choice, votes = counts.most_common(1)[0]
        verify = check[key]
        observed = sum(counts.values())
        verified = sum(verify.values())
        if observed >= 3 and votes >= .8*observed and verified >= 2 and verify[choice] >= .8*verified:
            rules[key] = choice
    correct = sum(rules.get(key) == command for readings, actions in validation for age, command in enumerate(actions)
                  if age for key in (signature(arm, age, readings[age], branch(readings[:2], test)),))
    count = sum(len(actions)-1 for _, actions in validation)
    return rules, correct/count


class ProjectedController:
    guards, table = {}, {}

    def __init__(self, reference, rules, test, arm, *, evidence=False):
        self.reference, self.rules, self.test, self.arm, self.evidence = reference, rules, test, arm, evidence
        self.representation, self.fallback = self, reference.fallback

    def read(self, observation):
        return observation[0] if self.evidence else observation

    def start(self, observation):
        reading = self.read(observation)
        return self.reference.representation.start(reading), 0, reading, False

    def advance(self, state, command, observation):
        original, age, reading, early = state
        following = self.read(observation)
        if age == 0:
            early = branch((reading, following), self.test)
        return self.reference.representation.advance(original, command, following), age+1, following, early

    def action(self, state, remaining, abort=False):
        if abort:
            return self.fallback
        original, age, reading, early = state
        changed = self.rules.get(signature(self.arm, age, reading, early)) if age else None
        return self.reference.action(original, remaining) if changed is None else changed


def independent_admission(panel, family, law, seed, controller):
    world = panel.Episodes(family, law, 0, f'joint-history-entry:{seed}')
    try:
        capability = world.pressure_capability()
        floor = panel.enforced_floor(family, law)
        checked = CheckedTrials(EvidenceEpisodes(world, world.read_before_action))
        reference = DeadlineController(panel.reference(world))
        with patch.object(admission, 'control', lambda *_args, **kwargs: DeadlineController(controller(world, **kwargs))):
            active, receipt = admission.short_admission(world, checked, reference, capability,
                (0., 'projection', ()), floor, lambda _: world.raw, seed, reset=authenticated_reset)
        operation = min(OPERATIONAL, *(pressure(capability.catalogue).operation_cap(risk) for risk in INTERVALS))
        return active is not None, receipt['status'], operation, world.spent
    finally:
        world.close()


def case(identity):
    family, law, draw = identity
    panel = PANELS[family]
    seed = f'joint-history-projection:{family}:{draw}'
    floor = panel.enforced_floor(family, law)
    width = panel.ceiling(family, law)-floor
    logs = [panel.fixed_trial(family, law, f'{seed}:teacher:{index}', lambda world: panel.witness(world, law), None)
            for index in range(FIT+CHECK)]
    episodes = [trace(sample) for sample in logs]
    test = supported_split([readings[:2] for readings, _ in episodes[:FIT]])
    result = []
    for arm in ARMS:
        rules, agreement = project(episodes[:FIT], episodes[FIT:], test, arm, seed)

        def controller(world, *, evidence=False):
            return ProjectedController(DeadlineController(panel.reference(world)), rules, test, arm, evidence=evidence)

        approved, status, operation, charge = independent_admission(panel, family, law, seed, controller)
        assessed = [panel.fixed_trial(family, law, f'{seed}:assessment:{index}', controller, None).raw
                    for index in range(ASSESSMENT_RESETS)]
        gain = (mean(assessed)-floor)/width
        result.append(dict(family=family, law=law, draw=draw, arm=arm, rules=len(rules), validation_agreement=agreement,
                           split=test is not None, teacher_gain=(mean(sample.raw for sample in logs[FIT:])-floor)/width,
                           teacher_losses=sum(sample.raw < floor for sample in logs),
                           raw_gain=gain, certified_gain=operation*gain if approved else 0.,
                           approved=approved, status=status, charge=charge,
                           raw_losses=sum(value < floor for value in assessed)))
    return result


def manifest():
    return dict(panels={family: panel.lock() for family, panel in PANELS.items()},
                sources={name: file_hash(ROOT/name) for name in SOURCES})


def seal():
    if read_json(LOCK) != manifest():
        raise ValueError('the registered joint-history projection changed')
    return file_hash(LOCK)


def matrix():
    seal()
    return dict(include=[dict(family=family, law=law) for family, law in product(PANELS, feedback.LAWS)])


def generate(family, law, output, workers):
    signature = seal()
    if family not in PANELS or law not in feedback.LAWS:
        raise ValueError('use a registered family and law')
    output.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = [row for matched in pool.map(case, product((family,), (law,), DRAWS), chunksize=2) for row in matched]
    path = output/f'{family}-{law}.csv'
    write_csv(path, rows)
    write_json(path.with_suffix('.json'), dict(lock=signature, sha256=file_hash(path), rows=len(rows)))


def aggregate(source, output):
    signature = seal()
    expected = {f'{family}-{law}.csv': (family, law) for family, law in product(PANELS, feedback.LAWS)}
    paths = sorted(source.rglob('*.csv'))
    if len(paths) != len(expected) or {path.name for path in paths} != expected.keys():
        raise ValueError('all registered family-law sources are required')
    gains, cells, receipts = {}, {}, []
    for path in paths:
        family, law = expected[path.name]
        with path.open(newline='', encoding='utf-8') as handle:
            records = list(DictReader(handle))
        receipt = read_json(path.with_suffix('.json'))
        if receipt != dict(lock=signature, sha256=file_hash(path), rows=len(DRAWS)*len(ARMS)):
            raise ValueError(f'the source seal changed for {path.name}')
        actual = tuple((row['family'], row['law'], int(row['draw']), row['arm']) for row in records)
        if actual != tuple(product((family,), (law,), DRAWS, ARMS)):
            raise ValueError(f'the shared witness draw roster changed for {path.name}')
        for arm in ARMS:
            group = [row for row in records if row['arm']==arm]
            values = [float(row['certified_gain']) for row in group]
            gains[family, law, arm] = values
            cells[family, law, arm] = dict(family=family, law=law, arm=arm, draws=len(group), certified_gain=mean(values),
                approved=sum(row['approved']=='True' for row in group), split=sum(row['split']=='True' for row in group),
                raw_losses=sum(int(row['raw_losses']) for row in group),
                approved_loss_draws=sum(row['approved']=='True' and int(row['raw_losses']) > 0 for row in group),
                **{key: mean(float(row[key]) for row in group) for key in (
                    'raw_gain', 'teacher_gain', 'teacher_losses', 'validation_agreement', 'rules', 'charge')})
        receipts.append(dict(family=family, law=law, **receipt))

    joint = ARMS[-1]

    def difference(family, law, arm):
        return [a-b for a,b in zip(gains[family, law, joint], gains[family, law, arm], strict=True)]

    paired = {}
    for arm in ARMS[:-1]:
        differences = [difference(TARGET, law, arm) for law in REGIMES]
        by_draw = [mean(values) for values in zip(*differences, strict=True)]
        paired[arm] = dict(lift=mean(by_draw), p=sign_tail(by_draw))
    target_misses = [law for law in REGIMES if cells[TARGET, law, joint]['certified_gain'] < .80
                     or any(mean(difference(TARGET, law, arm)) < .20 for arm in ARMS[:-1])]
    preservation = [(family, law) for family, law in product(PANELS, REGIMES) if family != TARGET
                    and any(mean(difference(family, law, arm)) < -.025 for arm in ARMS[:2])]
    approved_losses = {arm: sum(cell['approved_loss_draws'] for cell in cells.values() if cell['arm']==arm)
                       for arm in ARMS}
    passes = (not target_misses and not preservation and approved_losses[joint] == 0
              and all(item['p'] <= .025 for item in paired.values()))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output/'cells.csv', list(cells.values()))
    write_csv(output/'source-receipts.csv', receipts)
    write_json(output/'verdict.json', dict(passed=passes, laminate_misses=target_misses, paired_laminate_effects=paired,
               preservation_misses=preservation, approved_loss_draws=approved_losses))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='operation', required=True)
    commands.add_parser('matrix')
    generator = commands.add_parser('generate')
    generator.add_argument('--family', required=True)
    generator.add_argument('--law', required=True)
    generator.add_argument('--output', type=Path, required=True)
    generator.add_argument('--workers', type=int, default=2)
    report = commands.add_parser('assemble')
    report.add_argument('--source', type=Path, required=True)
    report.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.operation == 'matrix':
        print(json.dumps(matrix(), sort_keys=True))
    elif args.operation == 'generate':
        generate(args.family, args.law, args.output, args.workers)
    else:
        aggregate(args.source, args.output)
