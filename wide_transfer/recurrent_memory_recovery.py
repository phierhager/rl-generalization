"""Test a learned episode-level context under metered service and unannounced edits."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from csv import DictReader
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean
from unittest.mock import patch

from confirmatory.study import file_hash, read_json, write_csv, write_json
from wide_transfer import recurrent_failure_budget_development as service
from wide_transfer import recurrent_option_evaluation as assessment
from wide_transfer import recurrent_prefix_choice_development as prefix
from wide_transfer import recurrent_pressure_admission_development as admission
from wide_transfer import recurrent_program_factorial as factorial
from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.monitored_composition_evaluation import live_at
from wide_transfer.panel import REGIMES
from wide_transfer.recurrent_global_screen import survey, surveyed_proposal
from wide_transfer.recurrent_option_learning import ANY, GLOBAL_TARGET, MIN_GAIN, SCREEN_RESETS
from wide_transfer.recurrent_option_learning import control as original_control
from wide_transfer.recurrent_option_learning import discover, fit, pressures, subset_review
from wide_transfer.recurrent_screen_evaluation import INTERVALS
from wide_transfer.reset_receipt_development import authenticated_reset
from wide_transfer.reset_role_evaluation import schedule
from wide_transfer.scope_monitor_evaluation import LAWS
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.triggered_audit_panel import raw_return
from wide_transfer.triggered_audit_transfer import PHASES
from wide_transfer.verify import ROOT


EARLY_CONTEXT = 'early_public_context'
NAMESPACE = 'disclosed-recurrent-memory-recovery'
ARMS = 'survey', 'early_context_recovery'
DRAWS = tuple(range(1849400, 1849412))
MIN_ROUNDS, MAX_ROUNDS = 14, 24
PANELS = {family: factorial.PANELS[family] for family in
          ('latent_skill_retention', 'compressor_surge', 'intermittent_checkpoint', 'latent_mosaic')}
LOCK = ROOT / 'wide_transfer' / 'recurrent-memory-recovery-lock.json'
SOURCES = ('.github/workflows/wide-transfer-recurrent-memory-recovery.yml',
           'WIDE_TRANSFER_RECURRENT_MEMORY_RECOVERY.md', 'wide_transfer/recurrent_memory_recovery.py',
           'wide_transfer/recurrent-program-factorial-verdict.json')


class EarlyContext(prefix.Continuation):
    def __init__(self, reference, choice, evidence):
        super().__init__(reference, choice)
        self.evidence = evidence

    def reading(self, observation):
        return observation[0] if self.evidence else observation

    def start(self, observation):
        return super().start(self.reading(observation))

    def advance(self, context, action, observation):
        return super().advance(context, action, self.reading(observation))


def memory_rules(rules):
    return bool(rules and rules[0][0] == EARLY_CONTEXT)


def control(reference, horizon, rules, *, evidence=False):
    if not memory_rules(rules):
        return original_control(reference, horizon, rules, evidence=evidence)
    _, time, token = rules[0]
    return DeadlineController(EarlyContext(reference, prefix.Choice(rules[1], rules[2], (time, token)), evidence))


def sample(world, reader, reference, programs, rounds, seed, mode, floor, score):
    order = Random(f'early-program-order:{seed}')
    bank = list(programs)
    actors = {program: DeadlineController(EarlyContext(reference, prefix.Choice(program), True)) for program in bank}
    groups = ([], [])
    for number in range(rounds):
        order.shuffle(bank)
        for program in bank:
            trial, value, _, authenticated = authenticated_reset(world, reader, actors[program], mode, floor, score)
            if not authenticated:
                return None
            if trial.trace[0][2].done:
                raise ValueError('the common reference prefix must reach the selection decision')
            readings = trial.observation[0], trial.trace[0][2].observation[0]
            groups[number % 2].append(prefix.Outcome(readings, program, value))
    return groups


def confirm(world, reader, reference, capability, floor, score, rules):
    actor = control(reference, reader.interface.horizon, rules, evidence=True)
    ordinary = capability.catalogue.ordinary
    ordinary_returns = []
    for mode, _ in product(pressures(capability), range(SCREEN_RESETS)):
        _, value, _, authenticated = authenticated_reset(world, reader, actor, mode, floor, score)
        if not authenticated:
            return None, 'mode_mismatch'
        if value < floor:
            return None, 'probe_loss'
        if mode == ordinary:
            ordinary_returns.append(value)
    return mean(ordinary_returns) - floor, 'complete'


def propose(world, reference, capability, deadline, seed, floor, score):
    reader = CheckedTrials(EvidenceEpisodes(world, world.read_before_action))
    start, horizon = reader.spent, reader.interface.horizon
    cap = horizon + 1
    keys, actions = discover(world, reference, capability, deadline, floor, score)
    single = tuple((action,) for action in actions)
    pairs = tuple((a, b) for a, b in product(actions, repeat=2) if a != b)
    programs = ((), *single, *pairs)
    bank = [(f'global-{index}', ((ANY, program),)) for index, program in enumerate((*single, *pairs))]
    choices, status, used = survey(world, reader, reference, capability, bank,
                                   reader.spent + (deadline - reader.spent) // 3, floor, score)
    global_start = reader.spent
    receipt = dict(start=start, global_charge=global_start-start, surveyed=used, memory_source=0, memory_screen=0)
    if status != 'complete' or choices and choices[0][0] >= GLOBAL_TARGET * (1.-floor):
        return choices, status, receipt

    screen_cost = len(pressures(capability)) * SCREEN_RESETS * cap
    memory_budget = 2 * (deadline - reader.spent) // 3
    rounds = min(MAX_ROUNDS, (memory_budget - screen_cost) // (cap * len(programs)))
    rounds -= rounds % 2
    if rounds >= MIN_ROUNDS:
        groups = sample(world, reader, reference, programs, rounds, seed, capability.catalogue.ordinary, floor, score)
        receipt['memory_source'] = reader.spent - global_start
        if groups is None:
            return (), 'mode_mismatch', receipt
        _, choice, _, _, _ = prefix.choose(*groups, programs, floor, 1.-floor)
        if choice.test is not None:
            rules = ((EARLY_CONTEXT, *choice.test), choice.otherwise, choice.when)
            checkpoint = reader.spent
            gain, memory_status = confirm(world, reader, reference, capability, floor, score, rules)
            receipt['memory_screen'] = reader.spent - checkpoint
            if memory_status == 'mode_mismatch':
                return (), memory_status, receipt
            incumbent = choices[0][0] if choices else 0.
            if gain is not None and gain >= max(MIN_GAIN, incumbent + .02):
                return ((gain, 'early-context', rules), *choices), 'complete', receipt

    fitted = fit(world, reference, keys, single, deadline - 2*screen_cost, seed, floor, score)
    context, status = subset_review(world, reader, reference, capability, fitted, deadline, floor, score)
    return tuple(sorted((*choices, *context), reverse=True)), status, receipt


def case(identity):
    family, law, draw = identity
    panel = PANELS[family]
    seed = f'{NAMESPACE}:{family}:{draw}'
    switch, clocks = schedule(seed)
    scorer = assessment.Evaluation(NAMESPACE, panel.FAMILIES, panel.regimes, panel.Episodes, panel.reference,
                                   panel.witness, panel.enforced_floor, raw_return, panel.ceiling)
    baseline = scorer.assess(family, law, seed)
    width = panel.ceiling(family, law) - baseline['value']
    evaluated, records = {None: baseline}, []
    for arm, builder in zip(ARMS, (surveyed_proposal, propose), strict=True):
        native = panel.Episodes(family, law, switch, f'training:{seed}')
        try:
            with patch.object(admission, 'control', control):
                ledger = service.run(native, panel.reference(native), seed, panel.enforced_floor(family, law),
                                     lambda _: native.raw, arm, limits=INTERVALS, after_loss=True,
                                     build=builder, entry_reset=authenticated_reset)
        finally:
            native.close()
        if ledger['refused'] or ledger['paid_losses']:
            raise ValueError('both arms must retain the verified paid protection')
        for phase, clock in zip(PHASES, clocks, strict=True):
            rules = live_at(ledger['timeline'], clock)
            if rules not in evaluated:
                with patch.object(assessment, 'control', control):
                    evaluated[rules] = scorer.assess_ticket(family, law, seed, ('recurrent', rules))
            value = evaluated[rules]
            share = live_at(ledger['release_probability'], clock)
            repairs = [attempt['finish'] for attempt in ledger['attempts'] if attempt['approved'] and
                       switch <= attempt['start'] and attempt['finish'] <= clock]
            attempts = [attempt for attempt in ledger['attempts'] if attempt['finish'] <= clock]
            records.append(dict(family=family, law=law, draw=draw, arm=arm, phase=phase, clock=clock, switch=switch,
                                gain=share*(value['value']-baseline['value'])/width, active=rules is not None,
                                memory=memory_rules(rules), operation=share, assessment_loss=value['harm'],
                                operational_loss=any(time <= clock for time in ledger['operational_losses']),
                                raw_loss=any(time <= clock for time in ledger['raw_losses']),
                                alarm=next((time for time, _ in ledger['alarms'] if time <= clock), None),
                                repair=repairs[0] if repairs else None,
                                memory_source=sum(a['fitted'].get('memory_source', 0) for a in attempts),
                                memory_scope=sum(a['fitted'].get('memory_screen', 0) for a in attempts)))
    return records


def manifest():
    return dict(previous_factorial=factorial.seal(), sources={name: file_hash(ROOT / name) for name in SOURCES})


def seal():
    if read_json(LOCK) != manifest():
        raise ValueError('the registered chronological memory comparison changed')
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
            values = [float(row['gain']) for row in group]
            for draw, value in zip(DRAWS, values, strict=True):
                gains[family, law, arm, phase, draw] = value
            cells.append(dict(family=family, law=law, arm=arm, phase=phase, draws=len(group), mean_gain=mean(values),
                              active=sum(row['active']=='True' for row in group), memory=sum(row['memory']=='True' for row in group),
                              repaired=sum(bool(row['repair']) for row in group), alarms=sum(bool(row['alarm']) for row in group),
                              assessment_losses=sum(row['assessment_loss']=='True' for row in group),
                              operational_losses=sum(row['operational_loss']=='True' for row in group),
                              raw_loss_draws=sum(row['raw_loss']=='True' for row in group),
                              memory_source=mean(int(row['memory_source']) for row in group),
                              memory_scope=mean(int(row['memory_scope']) for row in group)))
        receipts.append(dict(family=family, law=law, **receipt))

    original, treated = ARMS
    skill = 'latent_skill_retention'

    def differences(family, law, phase):
        return [gains[family, law, treated, phase, draw] - gains[family, law, original, phase, draw] for draw in DRAWS]

    effects = {}
    for phase in PHASES:
        contrasts = [mean(differences(skill, law, phase)[index] for law in REGIMES) for index in range(len(DRAWS))]
        effects[phase] = dict(mean=mean(contrasts), sign_p=factorial.sign_tail(contrasts))
    skill_cells = [cell for cell in cells if (cell['family'], cell['arm']) == (skill, treated) and cell['law'] in REGIMES]
    misses = [(cell['law'], cell['phase']) for cell in skill_cells if cell['mean_gain'] < .80]
    preservation = [(family, law, phase) for family, law, phase in product(PANELS, REGIMES, PHASES)
                    if family != skill and mean(differences(family, law, phase)) < -.025]
    final = [cell for cell in cells if cell['phase'] == PHASES[-1]]
    operation = {arm: sum(cell['operational_losses'] for cell in final if cell['arm'] == arm) for arm in ARMS}
    alarm_misses = [family for family in PANELS if sum(cell['alarms']*(1 if cell['arm']==treated else -1) for cell in final
                     if cell['family']==family and cell['law']=='stationary') > 1]
    passed = (not misses and not preservation and operation[treated] <= operation[original] and not alarm_misses
              and all(item['mean'] >= .10 and item['sign_p'] <= .025 for item in effects.values()))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / 'cells.csv', cells)
    write_csv(output / 'source-receipts.csv', receipts)
    write_json(output / 'verdict.json', dict(passed=passed, skill_target_misses=misses, skill_effects=effects,
               preservation_misses=preservation, operational_loss_counts=operation, stationary_alarm_misses=alarm_misses))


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
