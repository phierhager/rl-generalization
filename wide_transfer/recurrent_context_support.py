"""Measure public context support before spending a protected program budget."""

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from csv import DictReader
from functools import partial
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean
from unittest.mock import patch

from confirmatory.study import file_hash, read_json, write_csv, write_json
from wide_transfer import recurrent_memory_recovery as memory
from wide_transfer import recurrent_prefix_choice_development as prefix
from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.recurrent_global_screen import survey
from wide_transfer.recurrent_option_learning import ANY, GLOBAL_TARGET, MIN_GAIN, SCREEN_RESETS
from wide_transfer.recurrent_option_learning import discover, fit, pressures, subset_review
from wide_transfer.reset_receipt_development import authenticated_reset
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.verify import ROOT


DRAWS = tuple(range(1849580, 1849592))
ARMS = 'survey', 'unrestricted_memory', 'supported_uniform', 'supported_balanced'
PANELS, LAWS, PHASES = memory.PANELS, memory.LAWS, memory.PHASES
LOCK = ROOT / 'wide_transfer' / 'recurrent-context-support-lock.json'
SOURCES = ('.github/workflows/wide-transfer-recurrent-context-support.yml',
           'WIDE_TRANSFER_RECURRENT_CONTEXT_SUPPORT.md', 'wide_transfer/recurrent_context_support.py',
           'wide_transfer/recurrent-memory-recovery-verdict.json')


def supported_split(histories):
    if len(histories) < 24:
        return None
    choices = []
    for age, readings in enumerate(zip(*histories, strict=True)):
        common = Counter(readings).most_common(2)
        if len(common) == 2:
            (first, count), (_, other) = common
            if count + other >= .90*len(readings) and min(count, other) >= .25*len(readings):
                choices.append((min(count, other), count+other, -age, (age, first)))
    return max(choices, default=(0, 0, 0, None))[-1]


def fitted_choice(training, validation, programs, test, floor):
    groups, counts = prefix.evidence(training, test)
    branches = False, True
    shared = [program for program in programs if all(prefix.usable(groups[branch, program], floor)
                                                     for branch in branches)]
    if not shared:
        return None
    pooled = max(shared, key=lambda program: sum(counts[branch]*mean(groups[branch, program]) for branch in branches))
    contenders = [max((program for program in programs if prefix.usable(groups[branch, program], floor)),
                      key=lambda program: mean(groups[branch, program]), default=pooled) for branch in branches]
    if contenders[0] == contenders[1]:
        return None
    choice = prefix.Choice(contenders[0], contenders[1], test)
    fit = prefix.contrast(training, choice, pooled, floor)
    check = prefix.contrast(validation, choice, pooled, floor)
    return choice if fit is not None and fit > 0. and check is not None and check >= prefix.MIN_SPLIT_GAIN*(1.-floor) else None


class AssignedProgram(memory.EarlyContext):
    def __init__(self, reference, choose):
        super().__init__(reference, prefix.Choice(()), True)
        self.choose = choose
        self.selected = None

    def advance(self, context, action, observation):
        updated = super().advance(context, action, observation)
        if context[1] == 0:
            self.selected = self.choose(updated[2])
            return (*updated[:3], self.selected)
        return updated


def balanced_sample(world, reader, reference, programs, rounds, seed, mode, floor, score, test):
    allocation = Random(f'balanced-early-program:{seed}')
    queues = defaultdict(list)
    groups = [], []
    for number in range(rounds * len(programs)):
        fold = number // len(programs) % 2

        def choose(readings):
            slot = queues[fold, readings[test[0]] == test[1]]
            if not slot:
                slot.extend(programs)
                allocation.shuffle(slot)
            return slot.pop()

        program = AssignedProgram(reference, choose)
        actor = DeadlineController(program)
        trial, payout, _, verified = authenticated_reset(world, reader, actor, mode, floor, score)
        if not verified:
            return None
        if program.selected is None or trial.trace[0][2].done:
            raise ValueError('every balanced assignment requires the shared prefix and a selected program')
        observations = trial.observation[0], trial.trace[0][2].observation[0]
        groups[fold].append(prefix.Outcome(observations, program.selected, payout))
    return groups


def propose(world, reference, capability, deadline, seed, floor, score, *, balanced):
    reader = CheckedTrials(EvidenceEpisodes(world, world.read_before_action))
    start, cap = reader.spent, reader.interface.horizon+1
    histories = []

    def observe(trial):
        if trial.trace and not trial.trace[0][2].done:
            histories.append((trial.observation, trial.trace[0][2].observation))
        return score(trial)

    keys, actions = discover(world, reference, capability, deadline, floor, observe)
    single = tuple((action,) for action in actions)
    pairs = tuple((a, b) for a, b in product(actions, repeat=2) if a != b)
    programs = ((), *single, *pairs)
    bank = [(f'global-{index}', ((ANY, program),)) for index, program in enumerate((*single, *pairs))]
    choices, status, used = survey(world, reader, reference, capability, bank,
                                   reader.spent + (deadline-reader.spent)//3, floor, score)
    global_start = reader.spent
    receipt = dict(start=start, global_charge=global_start-start, surveyed=used, memory_source=0, memory_screen=0,
                   context_eligible=False)
    if status != 'complete' or choices and choices[0][0] >= GLOBAL_TARGET * (1.-floor):
        return choices, status, receipt
    screen_cost = len(pressures(capability))*SCREEN_RESETS*cap
    test = supported_split(histories)
    receipt['context_eligible'] = test is not None
    rounds = min(memory.MAX_ROUNDS, (2*(deadline-reader.spent)//3-screen_cost)//(cap*len(programs)))
    rounds -= rounds % 2
    if test is not None and rounds >= memory.MIN_ROUNDS:
        collect = partial(balanced_sample, test=test) if balanced else memory.sample
        groups = collect(world, reader, reference, programs, rounds, seed, capability.catalogue.ordinary, floor, score)
        receipt['memory_source'] = reader.spent-global_start
        if groups is None:
            return (), 'mode_mismatch', receipt
        choice = fitted_choice(*groups, programs, test, floor)
        if choice is not None:
            rules = ((memory.EARLY_CONTEXT, *choice.test), choice.otherwise, choice.when)
            before = reader.spent
            gain, screen_status = memory.confirm(world, reader, reference, capability, floor, score, rules)
            receipt['memory_screen'] = reader.spent-before
            if screen_status == 'mode_mismatch':
                return (), screen_status, receipt
            incumbent = choices[0][0] if choices else 0.
            if gain is not None and gain >= max(MIN_GAIN, incumbent+.02):
                return ((gain, 'supported-early-context', rules), *choices), 'complete', receipt
    proposal = fit(world, reference, keys, single, deadline-2*screen_cost, seed, floor, score)
    context, status = subset_review(world, reader, reference, capability, proposal, deadline, floor, score)
    return tuple(sorted((*choices, *context), reverse=True)), status, receipt


def case(identity):
    original = memory.case(identity)
    baseline = [row for row in original if row['arm'] == memory.ARMS[0]]
    recovery = [row for row in original if row['arm'] == memory.ARMS[1]]
    by_arm = dict(zip(ARMS[:2], (baseline, recovery), strict=True))
    for arm in ARMS[2:]:
        fits = []

        def builder(world, *args):
            result = propose(world, *args, balanced=arm == 'supported_balanced')
            fits.append((world.spent, result[2]['context_eligible']))
            return result

        with patch.object(memory, 'propose', builder):
            rows = memory.case(identity)
        if [row for row in rows if row['arm'] == memory.ARMS[0]] != baseline:
            raise ValueError('the matched survey arm must reproduce in every chronological comparison')
        by_arm[arm] = [dict(row, eligible_fits=sum(eligible for finish, eligible in fits if finish <= row['clock']))
                       for row in rows if row['arm'] == memory.ARMS[1]]
    return [dict(row, arm=arm, eligible_fits=row.get('eligible_fits', 0)) for arm in ARMS for row in by_arm[arm]]


def manifest():
    return dict(previous_memory=memory.seal(), sources={name: file_hash(ROOT / name) for name in SOURCES})


def seal():
    if read_json(LOCK) != manifest():
        raise ValueError('the registered context support comparison changed')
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


def aggregate(source, output):
    signature = seal()
    lookup = {f'{family}-{law}.csv': (family, law) for family, law in product(PANELS, LAWS)}
    paths = sorted(source.rglob('*.csv'))
    if len(paths) != len(lookup) or {path.name for path in paths} != lookup.keys():
        raise ValueError('the report requires every original family-law source once')
    cells, gains, receipts = [], {}, []
    for path in paths:
        family, law = lookup[path.name]
        with path.open(newline='', encoding='utf-8') as stream:
            records = list(DictReader(stream))
        receipt = read_json(path.with_suffix('.json'))
        if receipt != dict(lock=signature, sha256=file_hash(path), rows=len(DRAWS)*len(ARMS)*len(PHASES)):
            raise ValueError(f'the source seal changed for {path.name}')
        actual = tuple((row['family'], row['law'], int(row['draw']), row['arm'], row['phase']) for row in records)
        if actual != tuple(product((family,), (law,), DRAWS, ARMS, PHASES)):
            raise ValueError(f'the chronological roster changed for {path.name}')
        for arm, phase in product(ARMS, PHASES):
            group = [row for row in records if (row['arm'], row['phase']) == (arm, phase)]
            values = tuple(float(row['gain']) for row in group)
            gains[family, law, arm, phase] = values
            cells.append(dict(family=family, law=law, arm=arm, phase=phase, draws=len(group), mean_gain=mean(values),
                              active=sum(row['active']=='True' for row in group), memory=sum(row['memory']=='True' for row in group),
                              repaired=sum(bool(row['repair']) for row in group), alarms=sum(bool(row['alarm']) for row in group),
                              assessment_losses=sum(row['assessment_loss']=='True' for row in group),
                              operational_losses=sum(row['operational_loss']=='True' for row in group),
                              raw_loss_draws=sum(row['raw_loss']=='True' for row in group),
                              eligible_draws=sum(int(row['eligible_fits']) > 0 for row in group),
                              memory_source=mean(int(row['memory_source']) for row in group),
                              memory_scope=mean(int(row['memory_scope']) for row in group)))
        receipts.append(dict(family=family, law=law, **receipt))

    original, unrestricted, uniform, treated = ARMS
    skill, ordinary = 'latent_skill_retention', memory.REGIMES

    def differences(family, law, phase, method, control):
        return tuple(a-b for a, b in zip(gains[family, law, method, phase], gains[family, law, control, phase], strict=True))

    effects = {}
    for phase in PHASES:
        by_law = [differences(skill, law, phase, treated, original) for law in ordinary]
        contrasts = [mean(draw) for draw in zip(*by_law, strict=True)]
        effects[phase] = dict(mean=mean(contrasts), sign_p=memory.factorial.sign_tail(contrasts))
    skill_misses = [(law, phase) for law, phase in product(ordinary, PHASES)
                    if mean(gains[skill, law, treated, phase]) < .80]
    preservation = [(family, law, phase) for family, law, phase in product(PANELS, ordinary, PHASES)
                    if family != skill and mean(differences(family, law, phase, treated, original)) < -.025]
    final = [cell for cell in cells if cell['phase'] == PHASES[-1]]
    operation = {arm: sum(cell['operational_losses'] for cell in final if cell['arm'] == arm) for arm in ARMS}
    alarms = {(cell['family'], cell['arm']): cell['alarms'] for cell in final if cell['law']=='stationary'}
    alarm_misses = [family for family in PANELS if alarms[family, treated] - alarms[family, original] > 1]
    ablations = {family: {phase: {
        'support_vs_unrestricted': mean(mean(differences(family, law, phase, uniform, unrestricted)) for law in ordinary),
        'balance_vs_uniform': mean(mean(differences(family, law, phase, treated, uniform)) for law in ordinary)}
        for phase in PHASES} for family in PANELS}
    passed = (not skill_misses and not preservation and operation[treated] <= operation[original] and not alarm_misses
              and all(item['mean'] >= .10 and item['sign_p'] <= .025 for item in effects.values()))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / 'cells.csv', cells)
    write_csv(output / 'source-receipts.csv', receipts)
    write_json(output / 'verdict.json', dict(passed=passed, skill_target_misses=skill_misses, skill_effects=effects,
               preservation_misses=preservation, operational_loss_counts=operation, stationary_alarm_misses=alarm_misses,
               ablations=ablations))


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
        print(json.dumps(matrix(), sort_keys=True))
    elif args.operation == 'generate':
        generate(args.family, args.law, args.output, args.workers)
    else:
        aggregate(args.source, args.output)
