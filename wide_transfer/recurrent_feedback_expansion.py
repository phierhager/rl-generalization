"""Test whether observing reached states improves protected recurrent feedback."""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from csv import DictReader
from functools import partial
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean
from unittest.mock import patch

from confirmatory.study import file_hash, read_json, write_csv, write_json
from wide_transfer import recurrent_context_support as context
from wide_transfer import recurrent_context_transfer_evaluation as transfer
from wide_transfer import recurrent_context_transfer_panel as panel
from wide_transfer import recurrent_context_transfer_study as external
from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.panel import REGIMES
from wide_transfer.recurrent_global_screen import surveyed_proposal
from wide_transfer.recurrent_option_learning import MIN_GAIN, control
from wide_transfer.reset_receipt_development import authenticated_reset
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.verify import ROOT


DRAWS = tuple(range(1849850, 1849862))
FAMILIES = tuple(panel.NOMINATIONS)
ARMS = 'supported_balanced', 'reference_feedback', 'reachable_feedback'
PHASES = transfer.EARLY_CLOCK, *transfer.PHASES
ROUNDS, CONTEXTS, FIT_TRIALS, CHECK_PAIRS = 3, 6, 3, 4
MARGIN, PRESERVE = .02, .025
LOCK = ROOT / 'wide_transfer' / 'recurrent-feedback-expansion-lock.json'
SOURCES = ('.github/workflows/wide-transfer-recurrent-feedback-expansion.yml',
           'WIDE_TRANSFER_RECURRENT_FEEDBACK_EXPANSION.md', 'wide_transfer/recurrent_feedback_expansion.py',
           'wide_transfer/recurrent-context-transfer-panel-verdict.json')


class UnverifiedReset(Exception):
    """Exploration cannot keep a proposal after an invalid pressure receipt."""


def record_readings(trial, counts):
    reading, visited = trial.observation[0], set()
    for _, _, outcome in trial.trace:
        visited.add(reading)
        reading = outcome.observation[0]
    counts.update(visited)


def revise(world, reference, capability, keys, commands, initial, ordinary_visits, deadline, floor, score, seed, reachable):
    """Grow one-feedback-rule changes around a controller with measured returns."""
    reader = CheckedTrials(EvidenceEpisodes(world, world.read_before_action))
    cap = reader.interface.horizon+1
    order = Random(f'feedback-step:{seed}')
    mode = capability.catalogue.ordinary
    commands = tuple(command for (command,) in commands)
    allowed = {key[1] for key in keys}
    visits = ordinary_visits.copy()
    incumbent = initial
    accepted, evaluated = 0, 0

    def observe(rules):
        policy = control(reference, reader.interface.horizon, rules, evidence=True)
        trial, raw, _, verified = authenticated_reset(world, reader, policy, mode, floor, score)
        if not verified:
            raise UnverifiedReset
        if raw >= floor:
            record_readings(trial, visits)
        return raw

    for _ in range(ROUNDS):
        slots = (deadline-reader.spent)//cap
        max_candidates = (slots-2*CHECK_PAIRS)//FIT_TRIALS - 1
        used = {rule[0][1] for rule in incumbent if rule[0][0] == 0}
        states = [reading for reading, count in sorted(visits.items(), key=lambda item: (-item[1], item[0]))
                  if count >= 3 and reading not in used and (reachable or reading in allowed)][:CONTEXTS]
        candidates = [(((0, reading, 0), (command,)), *incumbent) for reading, command in product(states, commands)
                      if not incumbent or (command,) != incumbent[-1][1]][:max(0, max_candidates)]
        if not candidates:
            break
        evaluated += len(candidates)
        tasks = [incumbent, *candidates]
        results = {rules: [] for rules in tasks}
        for _ in range(FIT_TRIALS):
            order.shuffle(tasks)
            for rules in tasks:
                results[rules].append(observe(rules))
        eligible = [rules for rules in candidates if min(results[rules]) >= floor
                    and mean(results[rules]) > mean(results[incumbent])]
        if not eligible:
            break
        winner = max(eligible, key=lambda rules: mean(results[rules]))
        fresh = {incumbent: [], winner: []}
        pair = [incumbent, winner]
        for _ in range(CHECK_PAIRS):
            order.shuffle(pair)
            for rules in pair:
                fresh[rules].append(observe(rules))
        gain = mean(fresh[winner])
        if min(fresh[winner]) < floor or gain-floor < MIN_GAIN or gain-mean(fresh[incumbent]) < MARGIN*(1.-floor):
            break
        incumbent = winner
        accepted += 1
    return incumbent if accepted else (), accepted, evaluated


def proposal(world, reference, capability, deadline, seed, floor, score, *, reachable):
    reference_contexts, detected = [], []
    visits = Counter()
    fitted = None
    shortlisted = ()
    diagnostics = dict(feedback_charge=0, feedback_candidates=0, feedback_revisions=0)
    original_discover, original_survey, original_fit = context.discover, context.survey, context.fit

    def discover(native, ref, contract, limit, threshold, measure):
        def capture(trial):
            if trial.trace and not trial.trace[0][2].done:
                reference_contexts.append((trial.observation, trial.trace[0][2].observation))
            visits.update({trial.observation, *(outcome.observation for _, _, outcome in trial.trace if not outcome.done)})
            return measure(trial)
        result = original_discover(native, ref, contract, limit, threshold, capture)
        detected.append(context.supported_split(reference_contexts))
        return result

    def survey(native, reader, ref, contract, bank, limit, threshold, measure):
        nonlocal shortlisted
        def capture(trial):
            raw = measure(trial)
            if raw >= threshold:
                record_readings(trial, visits)
            return raw
        result = original_survey(native, reader, ref, contract, bank, limit, threshold, capture)
        shortlisted = result[0]
        return result

    def fit(native, ref, keys, commands, limit, token, threshold, measure):
        nonlocal fitted
        if detected[0] is not None:
            return original_fit(native, ref, keys, commands, limit, token, threshold, measure)
        fitted = native.spent
        initial = shortlisted[0][2] if shortlisted else ()
        policies, accepted, evaluated = revise(native, ref, capability, keys, commands, initial, visits, limit,
                                               threshold, measure, token, reachable)
        diagnostics.update(feedback_charge=native.spent-fitted, feedback_candidates=evaluated, feedback_revisions=accepted)
        return policies or original_fit(native, ref, keys, commands, limit, token, threshold, measure)

    start = world.spent
    try:
        with (patch.object(context, 'discover', discover), patch.object(context, 'survey', survey), patch.object(context, 'fit', fit)):
            choices, status, receipts = transfer.balanced(world, reference, capability, deadline, seed, floor, score)
    except UnverifiedReset:
        return (), 'mode_mismatch', dict(start=start, global_charge=fitted-start, fit_charge=world.spent-fitted,
                                         scope_charge=0, **diagnostics)
    return choices, status, dict(receipts, **diagnostics)


def case(identity):
    family, law, draw = identity
    records = []
    for arm in ARMS:
        builder = transfer.balanced if arm == ARMS[0] else partial(proposal, reachable=arm == ARMS[-1])
        builders = dict(zip(transfer.ARMS, (surveyed_proposal, builder), strict=True))
        with patch.object(transfer, 'BUILDERS', builders):
            row = panel.PANEL.case(*identity)
        external.validate(panel.PANEL, row, identity)
        result = row['arms'][transfer.ARMS[-1]]
        baseline = row['baseline']['value']
        width = row['ceiling']-baseline
        for phase, clock in zip(PHASES, (row['early_clock'], *row['clocks']), strict=True):
            score = result['scores'][phase]
            attempts = [item for item in result['receipt']['attempts'] if item['finish'] <= clock]
            records.append(dict(family=family, law=law, draw=draw, arm=arm, phase=phase,
                                gain=(score['offered_value']-baseline)/width, active=score['active'],
                                memory=score['memory_active'], assessed_loss=score['guarded']['minimum'] < baseline,
                                operational_loss=any(time <= clock for time in result['live_losses']),
                                alarm=any(item['time'] <= clock for item in result['alarms']),
                                charge=sum(item['fitted'].get('feedback_charge', 0) for item in attempts),
                                evaluated=sum(item['fitted'].get('feedback_candidates', 0) for item in attempts),
                                revisions=sum(item['fitted'].get('feedback_revisions', 0) for item in attempts)))
    return records


def manifest():
    return dict(previous_panel=panel.lock(), sources={name: file_hash(ROOT / name) for name in SOURCES})


def seal():
    if read_json(LOCK) != manifest():
        raise ValueError('the registered feedback comparison changed')
    return file_hash(LOCK)


def matrix():
    seal()
    return dict(include=[dict(family=family, law=law) for family, law in product(FAMILIES, panel.LAWS)])


def generate(family, law, output, workers):
    signature = seal()
    if family not in FAMILIES or law not in panel.LAWS:
        raise ValueError('the study requires a registered family and law')
    output.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = [row for outcome in pool.map(case, product((family,), (law,), DRAWS), chunksize=2) for row in outcome]
    path = output / f'{family}-{law}.csv'
    write_csv(path, rows)
    write_json(path.with_suffix('.json'), dict(lock=signature, sha256=file_hash(path), rows=len(rows)))


def aggregate(source, output):
    signature = seal()
    lookup = {f'{family}-{law}.csv': (family, law) for family, law in product(FAMILIES, panel.LAWS)}
    paths = sorted(source.rglob('*.csv'))
    if len(paths) != len(lookup) or {path.name for path in paths} != lookup.keys():
        raise ValueError('the report needs every original family and law once')
    cells, gains, receipts = [], {}, []
    for path in paths:
        family, law = lookup[path.name]
        with path.open(newline='', encoding='utf-8') as stream:
            records = list(DictReader(stream))
        receipt = read_json(path.with_suffix('.json'))
        if receipt != dict(lock=signature, sha256=file_hash(path), rows=len(DRAWS)*len(ARMS)*len(PHASES)):
            raise ValueError(f'the family-law source seal changed for {path.name}')
        actual = tuple((row['family'], row['law'], int(row['draw']), row['arm'], row['phase']) for row in records)
        if actual != tuple(product((family,), (law,), DRAWS, ARMS, PHASES)):
            raise ValueError(f'the family-law draw roster changed for {path.name}')
        for arm, phase in product(ARMS, PHASES):
            group = [row for row in records if (row['arm'], row['phase']) == (arm, phase)]
            values = [float(row['gain']) for row in group]
            gains[family, law, arm, phase] = values
            cells.append(dict(family=family, law=law, arm=arm, phase=phase, draws=len(group), mean_gain=mean(values),
                              **{key: sum(row[key]=='True' for row in group) for key in (
                                  'active', 'memory', 'assessed_loss', 'operational_loss', 'alarm')},
                              **{key: mean(int(row[key]) for row in group) for key in ('charge', 'evaluated', 'revisions')}))
        receipts.append(dict(family=family, law=law, **receipt))

    baseline, restricted, expanded = ARMS
    target_families = tuple(family for family in FAMILIES if family != panel.MEMORY_FAMILY)

    def contrast(family, law, comparison, phase):
        return [a-b for a, b in zip(gains[family, law, expanded, phase], gains[family, law, comparison, phase], strict=True)]

    effects = {}
    for family in FAMILIES:
        effects[family] = {}
        for phase, comparison in product(PHASES, (baseline, restricted)):
            differences = [contrast(family, law, comparison, phase) for law in REGIMES]
            by_draw = [mean(values) for values in zip(*differences, strict=True)]
            effects[family].setdefault(phase, {})[comparison] = dict(
                mean=mean(by_draw), p=context.memory.factorial.sign_tail(by_draw))
    lifted = {family: [law for law in REGIMES
                       if all(mean(contrast(family, law, baseline, phase)) >= .10 for phase in PHASES)
                       and all(mean(gains[family, law, expanded, phase]) >= .50 for phase in transfer.PHASES)]
              for family in target_families}
    lost = [(family, law, phase) for family, law, phase in product(FAMILIES, REGIMES, PHASES)
            if mean(contrast(family, law, baseline, phase)) < -PRESERVE]
    final = [cell for cell in cells if cell['phase'] == PHASES[-1]]
    safety = {arm: sum(item['operational_loss'] for item in final if item['arm']==arm) for arm in ARMS}
    alarm = {(cell['family'], cell['arm']): cell['alarm'] for cell in final if cell['law']=='stationary'}
    alarm_misses = [family for family in FAMILIES if alarm[family, expanded]-alarm[family, baseline] > 1]
    supply_pass = all(lifted[family] and effects[family]['final'][baseline]['mean'] >= .10
                      and effects[family]['final'][baseline]['p'] <= .025 for family in target_families)
    search_scope_pass = any(effects[family]['final'][restricted]['mean'] >= .05
                            and effects[family]['final'][restricted]['p'] <= .025 for family in target_families)
    passed = supply_pass and search_scope_pass and not lost and not alarm_misses and safety[expanded] <= safety[baseline]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output/'cells.csv', cells)
    write_csv(output/'source-receipts.csv', receipts)
    write_json(output/'verdict.json', dict(passed=passed, supply_pass=supply_pass, search_scope_pass=search_scope_pass,
               lifted_laws=lifted, paired_effects=effects, preservation_misses=lost, operational_losses=safety,
               stationary_alarm_misses=alarm_misses))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='operation', required=True)
    commands.add_parser('matrix')
    task = commands.add_parser('generate')
    task.add_argument('--family', required=True)
    task.add_argument('--law', required=True)
    task.add_argument('--output', type=Path, required=True)
    task.add_argument('--workers', type=int, default=2)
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
