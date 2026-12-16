"""Learn history-conditioned feedback from protected randomized policy assignments."""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from csv import DictReader
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean

import numpy as np

from confirmatory.study import file_hash, read_json, write_csv, write_json
from wide_transfer import recurrent_context_transfer_evaluation as incumbent_policy
from wide_transfer import recurrent_feedback_expansion as reached
from wide_transfer import recurrent_joint_history_projection as projection
from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.panel import REGIMES
from wide_transfer.recurrent_context_support import supported_split
from wide_transfer.recurrent_option_learning import discover
from wide_transfer.recurrent_option_online import FIT_CHARGE
from wide_transfer.recurrent_program_factorial import sign_tail
from wide_transfer.reset_receipt_development import authenticated_reset
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.triggered_audit_transfer import ASSESSMENT_RESETS
from wide_transfer.verify import ROOT


ARMS = 'sealed_reached', 'current_reading', 'joint_history', 'checked_portfolio'
DRAWS = tuple(range(1850640, 1850656))
PANELS = projection.PANELS
LAWS = projection.feedback.LAWS
TARGET = projection.TARGET
PILOT, FIT, MAX_KEYS = 32, 144, 32
PAIR_RESETS, PRIOR, REPLACEMENT = 16, 2., .02
TARGET_GAIN, TARGET_LIFT, PRESERVATION = .65, .25, .025
LOCK = ROOT / 'wide_transfer' / 'recurrent-randomized-history-lock.json'
SOURCES = ('.github/workflows/wide-transfer-recurrent-randomized-history.yml',
           'WIDE_TRANSFER_RECURRENT_RANDOMIZED_HISTORY.md', 'wide_transfer/recurrent_randomized_history.py',
           'wide_transfer/recurrent-joint-history-projection-verdict.json', 'wide_transfer/recurrent_feedback_expansion.py',
           'wide_transfer/recurrent_context_transfer_evaluation.py', 'wide_transfer/recurrent-replication-native-requirements.txt')


class Assignment:
    """Define independent categorical assignments, including at unreached keys."""

    def __init__(self, seed, alternatives, supported=None):
        self.seed, self.alternatives, self.supported = seed, alternatives, supported
        self.choices = {}

    def get(self, key):
        if self.supported is not None and key[:2] not in self.supported:
            return None
        if key not in self.choices:
            self.choices[key] = Random(f'{self.seed}:{key}').randrange(len(self.alternatives))
        return self.alternatives[self.choices[key]]


@dataclass(frozen=True)
class Probe:
    group: bool
    assignment: Assignment
    raw: float


def readings(trial):
    initial = trial.observation[0]
    later = [result.observation[0] for _, _, result in trial.trace if not result.done]
    return initial, *later


def model(rows, keys, commands):
    """Fit marginal policy effects using assignments at both reached and unreached keys."""
    design = np.zeros((len(rows), len(keys) * len(commands)))
    for row_number, row in enumerate(rows):
        for key_number, key in enumerate(keys):
            command = row.assignment.get((*key, row.group))
            design[row_number, key_number*len(commands) + commands.index(command)] = 1.
    design -= design.mean(axis=0)
    rewards = np.array([row.raw for row in rows])
    gram = design.T @ design + PRIOR * np.eye(design.shape[1])
    effects = np.linalg.solve(gram, design.T @ (rewards-rewards.mean()))
    return effects.reshape((len(keys), len(commands)))


def fit(rows, keys, commands, test, *, condition):
    groups = ((False, True) if test is not None else (False,)) if condition else (None,)
    rules = {}
    for group in groups:
        selected = [row for row in rows if group is None or row.group == group]
        if len(selected) < 24:
            continue
        effects = model(selected, keys, commands)
        for key, scores in zip(keys, effects, strict=True):
            # The protected reference is the default when effects tie.
            best = int(np.argmax(scores))
            if best != 0:
                rules[key if group is None else (*key, group)] = commands[best]
    return rules


def source(panel, family, law, seed):
    world = panel.Episodes(family, law, 0, f'randomized-history-fit:{seed}')
    try:
        capability = world.pressure_capability()
        checked = CheckedTrials(EvidenceEpisodes(world, world.read_before_action))
        reference = DeadlineController(panel.reference(world))
        floor = panel.enforced_floor(family, law)
        mode = capability.catalogue.ordinary
        prefixes = []

        def capture(trial):
            if trial.trace and not trial.trace[0][2].done:
                prefixes.append((trial.observation, trial.trace[0][2].observation))
            return world.raw

        _, actions = discover(world, reference, capability, FIT_CHARGE, floor, capture)
        commands = (None, *actions)
        test = supported_split(prefixes)
        visits = Counter()

        def rollout(assignment):
            policy = DeadlineController(projection.ProjectedController(reference, assignment, test, 'joint_history', evidence=True))
            trial, raw, _, verified = authenticated_reset(world, checked, policy, mode, floor, lambda _: world.raw)
            return readings(trial), raw, verified

        for index in range(PILOT):
            observed, _, verified = rollout(Assignment(f'{seed}:pilot:{index}', commands))
            if not verified:
                return None, test, commands, (), world.spent, 'mode_mismatch'
            visits.update({(age % 2, reading) for age, reading in enumerate(observed[1:], 1)})
        ordered = sorted(visits.items(), key=lambda item: (-item[1], item[0]))
        keys = tuple(key for key, count in ordered[:MAX_KEYS] if count >= 4)
        allowed = frozenset(keys)
        rows = []
        cap = world.interface.horizon + 1
        for index in range(min(FIT, (FIT_CHARGE-world.spent)//cap)):
            assignment = Assignment(f'{seed}:fit:{index}', commands, allowed)
            observed, raw, verified = rollout(assignment)
            if not verified:
                return None, test, commands, keys, world.spent, 'mode_mismatch'
            group = len(observed) >= 2 and projection.branch(observed[:2], test)
            rows.append(Probe(group, assignment, raw))
        return rows, test, commands, keys, world.spent, 'complete'
    finally:
        world.close()


def reached_candidate(panel, family, law, seed):
    world = panel.Episodes(family, law, 0, f'randomized-history-incumbent:{seed}')
    try:
        reference = DeadlineController(panel.reference(world))
        choices, status, _ = reached.proposal(world, reference, world.pressure_capability(), FIT_CHARGE, seed,
                                              panel.enforced_floor(family, law), lambda _: world.raw, reachable=True)
        rules = choices[0][2] if status == 'complete' and choices else ()
        charge = world.spent
    finally:
        world.close()

    def controller(environment, *, evidence=False):
        reference = DeadlineController(panel.reference(environment))
        return incumbent_policy.control(reference, environment.interface.horizon, rules, evidence=evidence)

    return controller, status, charge, bool(rules)


def compare(panel, family, law, seed, incumbent, challenger):
    """Use fresh randomized protected comparisons before preferring a replacement."""
    world = panel.Episodes(family, law, 0, f'randomized-history-promotion:{seed}')
    try:
        checked = CheckedTrials(EvidenceEpisodes(world, world.read_before_action))
        mode = world.pressure_capability().catalogue.ordinary
        floor = panel.enforced_floor(family, law)
        policies = tuple(DeadlineController(make(world, evidence=True)) for make in (incumbent, challenger))
        order = Random(f'randomized-history-promotion-order:{seed}')
        differences = []
        for _ in range(PAIR_RESETS):
            returns = [0., 0.]
            first = order.getrandbits(1)
            for side in (first, 1-first):
                _, raw, _, verified = authenticated_reset(world, checked, policies[side], mode, floor, lambda _: world.raw)
                if not verified or raw < floor:
                    return False, world.spent
                returns[side] = raw
            differences.append(returns[1]-returns[0])
        return mean(differences) >= REPLACEMENT*(1.-floor) and sign_tail(differences) <= .05, world.spent
    finally:
        world.close()


def case(identity):
    family, law, draw = identity
    panel = PANELS[family]
    seed = f'randomized-history:{family}:{draw}'
    floor = panel.enforced_floor(family, law)
    width = panel.ceiling(family, law)-floor
    original, status, original_charge, has_rules = reached_candidate(panel, family, law, seed)
    logs, test, commands, keys, search_charge, search_status = source(panel, family, law, seed)
    entries = []

    def admit(arm, controller, fitted, candidate_status, charge, candidate_rules):
        approved, validation_status, operation, audit_charge = (
            projection.independent_admission(panel, family, law, seed, controller)
            if fitted else (False, candidate_status, 0., 0))
        entries.append((controller, operation, dict(family=family, law=law, draw=draw, arm=arm, approved=approved,
                        status=validation_status, rules=candidate_rules, search_charge=charge, audit_charge=audit_charge,
                        promotion_charge=0, selected=arm, split=test is not None, probe_rows=len(logs or ()), keys=len(keys),
                        mean_probe_gain=(mean(row.raw for row in logs)-floor)/width if logs else 0.,
                        probe_losses=sum(row.raw < floor for row in logs or ()))))

    admit(ARMS[0], original, has_rules, 'proposal_missing' if status == 'complete' else status, original_charge, '')
    for arm in ARMS[1:3]:
        condition = arm == 'joint_history'
        rules = fit(logs, keys, commands, test, condition=condition) if logs else {}
        representation = 'joint_history' if condition else 'late_only'

        def controller(environment, *, evidence=False, rules=rules, representation=representation):
            reference = DeadlineController(panel.reference(environment))
            return projection.ProjectedController(reference, rules, test, representation, evidence=evidence)

        admit(arm, controller, bool(rules), 'proposal_missing' if search_status == 'complete' else search_status,
              search_charge, len(rules))

    selected, promotion_charge = 0, 0
    _, _, incumbent = entries[0]
    challenger, _, joint = entries[2]
    if joint['approved']:
        preferred = True
        if incumbent['approved']:
            preferred, promotion_charge = compare(panel, family, law, seed, original, challenger)
        if preferred:
            selected = 2

    results = []
    for controller, operation, record in entries:
        scores = [panel.fixed_trial(family, law, f'{seed}:assessment:{index}', controller, None).raw
                  for index in range(ASSESSMENT_RESETS)]
        gain = (mean(scores)-floor)/width
        results.append(dict(record, raw_gain=gain, gain=operation*gain if record['approved'] else 0.,
                            raw_losses=sum(value < floor for value in scores)))
    results.append(dict(results[selected], arm=ARMS[-1], selected=ARMS[selected],
                        search_charge=original_charge+search_charge, promotion_charge=promotion_charge,
                        audit_charge=incumbent['audit_charge']+joint['audit_charge']))
    return results


def manifest():
    return dict(previous=projection.seal(), sources={name: file_hash(ROOT/name) for name in SOURCES})


def seal():
    if read_json(LOCK) != manifest():
        raise ValueError('the randomized history experiment changed')
    return file_hash(LOCK)


def matrix():
    seal()
    return dict(include=[dict(family=family, law=law) for family, law in product(PANELS, LAWS)])


def generate(family, law, output, workers):
    signature = seal()
    if family not in PANELS or law not in LAWS:
        raise ValueError('use a registered family and law')
    output.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = [row for batch in pool.map(case, product((family,), (law,), DRAWS), chunksize=2) for row in batch]
    path = output/f'{family}-{law}.csv'
    write_csv(path, rows)
    write_json(path.with_suffix('.json'), dict(lock=signature, sha256=file_hash(path), rows=len(rows)))


def aggregate(source_directory, output):
    signature = seal()
    expected = {f'{family}-{law}.csv': (family, law) for family, law in product(PANELS, LAWS)}
    paths = sorted(source_directory.rglob('*.csv'))
    if len(paths) != len(expected) or {path.name for path in paths} != expected.keys():
        raise ValueError('all registered family and law archives are required')
    gains, cells, receipts = {}, {}, []
    for path in paths:
        family, law = expected[path.name]
        with path.open(newline='', encoding='utf-8') as stream:
            records = list(DictReader(stream))
        receipt = read_json(path.with_suffix('.json'))
        if receipt != dict(lock=signature, sha256=file_hash(path), rows=len(DRAWS)*len(ARMS)):
            raise ValueError(f'the source seal changed for {path.name}')
        actual = tuple((row['family'], row['law'], int(row['draw']), row['arm']) for row in records)
        if actual != tuple(product((family,), (law,), DRAWS, ARMS)):
            raise ValueError(f'the randomized history roster changed for {path.name}')
        for arm in ARMS:
            group = [row for row in records if row['arm'] == arm]
            values = [float(row['gain']) for row in group]
            gains[family, law, arm] = values
            cells[family, law, arm] = dict(family=family, law=law, arm=arm, draws=len(group), certified_gain=mean(values),
                approved=sum(row['approved']=='True' for row in group), split=sum(row['split']=='True' for row in group),
                uses_challenger=sum(row['selected']=='joint_history' for row in group),
                raw_losses=sum(int(row['raw_losses']) for row in group),
                approved_loss_draws=sum(row['approved']=='True' and int(row['raw_losses']) > 0 for row in group),
                **{key: mean(float(row[key]) for row in group) for key in (
                    'raw_gain', 'search_charge', 'audit_charge', 'promotion_charge', 'probe_rows',
                    'keys', 'mean_probe_gain', 'probe_losses')})
        receipts.append(dict(family=family, law=law, **receipt))

    def difference(family, law, arm, against):
        return [a-b for a, b in zip(gains[family, law, arm], gains[family, law, against], strict=True)]

    joint, portfolio = ARMS[2:]
    effects = {}
    for arm, against in ((joint, ARMS[1]), (portfolio, ARMS[0])):
        differences = [difference(TARGET, law, arm, against) for law in REGIMES]
        by_draw = [mean(values) for values in zip(*differences, strict=True)]
        effects[arm] = dict(lift=mean(by_draw), p=sign_tail(by_draw))
    misses = [law for law in REGIMES if cells[TARGET, law, portfolio]['certified_gain'] < TARGET_GAIN
              or mean(difference(TARGET, law, portfolio, ARMS[0])) < TARGET_LIFT
              or mean(difference(TARGET, law, joint, ARMS[1])) < TARGET_LIFT]
    preservation = [(family, law) for family, law in product(PANELS, REGIMES) if family != TARGET
                    and mean(difference(family, law, portfolio, ARMS[0])) < -PRESERVATION]
    approved_losses = {arm: sum(cell['approved_loss_draws'] for cell in cells.values() if cell['arm'] == arm)
                       for arm in ARMS}
    near_oracle = {family: [law for law in REGIMES if cells[family, law, portfolio]['certified_gain'] >= .80]
                   for family in PANELS}
    passes = not (misses or preservation or approved_losses[portfolio]) and all(item['p'] <= .025 for item in effects.values())
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output/'cells.csv', list(cells.values()))
    write_csv(output/'source-receipts.csv', receipts)
    write_json(output/'verdict.json', dict(passed=passes, laminate_misses=misses, paired_laminate_effects=effects,
               preservation_misses=preservation, approved_loss_draws=approved_losses, near_oracle_laws=near_oracle))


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
