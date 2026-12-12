"""Locate the loss of late-response evidence in the completed chronological-history study."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from csv import DictReader
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from statistics import mean
from zipfile import ZipFile
import gzip
import json

from confirmatory.study import file_hash, read_json, write_csv
from wide_transfer import history_repair_panel as design
from wide_transfer.context_balanced_probes import Assignment, anticipation
from wide_transfer.decision_history import METHODS, discover, feature_bank
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.event_timed_repair import compile_program
from wide_transfer.feedback_composition import cutoff
from wide_transfer.guarded_transfer import OPERATIONAL
from wide_transfer.history_repair_study import matrix, roster, tuples
from wide_transfer.history_repair_tasks import command_for
from wide_transfer.verify import ROOT


LAWS = ('dynamics', 'aliased', 'misdirected')
RECEIPTS = ROOT / 'wide_transfer' / 'history-repair-panel-signed-source-receipts.csv'


def eligible(row):
    ledger = row['arms'][METHODS[-1]]
    repair, clock = ledger['repair'], row['clocks'][-1]
    fitted = (repair is not None and row['switch'] <= repair['start']
              and ledger['budget']['fit_finished'] <= clock and bool(repair['history_log']))
    return ledger, repair, fitted


def overlap(support, required):
    return [[all(support[pulse, action, fold] >= 2 for action in (None, action_for_pulse)) for fold in (0, 1)]
            for pulse, action_for_pulse in required.items()]


def balanced_overlap(histories, required, ready, commands, features, seed):
    simulator = Assignment((ready,), commands, features, seed, True)
    counts = Counter()
    for pulse, history, fold in histories:
        action = simulator.draw(ready, None, fold, history)
        if pulse is not None:
            counts[pulse, action, fold] += 1
    return all(all(pair) for pair in overlap(counts, required))


def case(row, reference):
    family, law, draw = (row[key] for key in ('family', 'regime', 'draw'))
    ledger, repair, fitted = eligible(row)
    recertified = (repair is not None and repair['approved']
                   and row['switch'] <= repair['start'] <= repair['finish'] <= row['clocks'][-1])
    raw = dict(family=family, law=law, draw=draw, fitted=fitted, recertified=recertified,
               passive_ready=False, targeted=False, reached=False, both_pulses=False,
               one_fold_overlap=False, two_fold_overlap=False, both_folds_both_pulses=False,
               balanced_known_feature_overlap=False, balanced_inferred_feature_overlap=False,
               ranked_cue=False, balanced_ranked_cue_overlap=False,
               ready_rule=False, two_correct_commands=False, checked_both_commands=False,
               late_candidate_trials=0, late_probe_hits=0, ready_rule_hits=0,
               active=ledger['scores']['final']['active'],
               two_use=OPERATIONAL * ledger['scores']['final']['guarded']['two_responses'])
    if not fitted:
        return raw
    task = design.MECHANISMS[family]
    ready, pulses = task.ready_token, task.pulse_tokens
    required = {pulse: command_for(direction) for direction, pulse in enumerate(pulses)}
    log = repair['history_log']
    discovered = (observation for initial, steps, _ in log['discovery']
                  for observation in (initial, *(step[2][0] for step in steps)))
    raw['passive_ready'] = ready in discovered
    attempts = repair['history']['attempts']
    raw['targeted'] = str(ready) in attempts
    if not raw['targeted']:
        return raw
    raw['late_candidate_trials'] = int(attempts[str(ready)])
    actions = set(entry[1] for entry in log['interventions'])
    fold_width = len(attempts) * len(actions)
    support, histories, visits = Counter(), [], []
    for index, (cue, action, history, _, _) in enumerate(log['interventions']):
        if cue != ready or history is None:
            continue
        raw['late_probe_hits'] += 1
        signal = next((token for token in reversed(history) if token in required), None)
        fold = (index // fold_width) % 2
        visits.append((signal, tuple(history), fold))
        if signal is not None:
            support[signal, action, fold] += 1
            histories.append((signal, tuple(history)))
    raw['reached'] = raw['late_probe_hits'] > 0
    raw['both_pulses'] = {signal for signal, _ in histories} == set(pulses)
    flags = overlap(support, required)
    raw['one_fold_overlap'] = any(any(pair) for pair in flags)
    raw['two_fold_overlap'] = any(all(pair) for pair in flags)
    raw['both_folds_both_pulses'] = all(all(pair) for pair in flags)
    if visits:
        commands = (None, *sorted(action for action in actions if action is not None))
        parent = tuples(repair['parent'])
        base = compile_program(reference, parent, task.horizon) if parent is not None else reference
        discovery = tuples(log['discovery'])
        start = cutoff(parent) if parent else 0
        cues, _ = discover(discovery, base, start, len(attempts))
        ranked, _ = anticipation(discovery, base, task.horizon, start, cues)
        _, expected = anticipation(discovery, base, task.horizon, start, (ready,))
        seed = f'history-support:{family}:{law}:{draw}'
        raw['balanced_known_feature_overlap'] = balanced_overlap(visits, required, ready, commands, {ready: set(pulses)}, seed)
        raw['balanced_inferred_feature_overlap'] = balanced_overlap(visits, required, ready, commands, expected, seed)
        raw['ranked_cue'] = ready in ranked
        raw['balanced_ranked_cue_overlap'] = raw['ranked_cue'] and raw['balanced_inferred_feature_overlap']

    candidate = repair['candidate']
    if candidate is None:
        return raw
    fitted_readings, rules = candidate[1]
    selected = {cue: (name, dict(commands)) for cue, name, commands in rules}
    raw['ready_rule'] = ready in selected
    if ready in selected:
        name, commands = selected[ready]
        feature = feature_bank(Counter(dict(fitted_readings)))[name]
        correct = [pulse for pulse, history in histories if commands.get(feature(history)) == required[pulse]]
        raw['ready_rule_hits'] = len(correct)
        raw['two_correct_commands'] = set(correct) == set(pulses)
    proof = repair['scope_fit']
    if proof is not None:
        ready_commands = {command for (cue, _context), command, _reading, _last in proof['permissions'][1] if cue == ready}
        raw['checked_both_commands'] = set(required.values()) <= ready_commands
    return raw


def examine(work):
    family, shard, signature, cached = work
    archive = Path(cached['path'])
    if (archive.stat().st_size != int(signature['bytes']) or file_hash(archive) != signature['archive_sha256']
            or int(signature['artifact']) != cached['id']):
        raise ValueError('a source archive did not reproduce its original GitHub identity')
    stem = f'{family}-{shard}.jsonl'
    with ZipFile(archive) as zipped:
        if set(zipped.namelist()) != {stem + '.gz', stem + '.json'} or len(zipped.namelist()) != 2:
            raise ValueError('a source archive changed its members')
        manifest = json.loads(zipped.read(stem + '.json'))
        payload = zipped.read(stem + '.gz')
    if (manifest['lock'] != design.lock() or sha256(payload).hexdigest() != manifest['sha256']
            or manifest['sha256'] != signature['payload_sha256']):
        raise ValueError('the context support analysis must use the original registered payload')
    expected = set(roster(design, family, shard))
    rows = []
    native = design.Episodes(family, 'dynamics', 0, f'history-support:{family}')
    try:
        reference = DeadlineController(design.reference(native))
    finally:
        native.close()
    with gzip.open(BytesIO(payload), 'rt', encoding='utf-8') as source:
        for line in source:
            row = json.loads(line)
            identity = row['family'], row['regime'], row['draw']
            expected.remove(identity)
            if identity[1] in LAWS:
                rows.append(case(row, reference))
    if expected:
        raise ValueError('the verified original archive omitted cases')
    return rows


def report(cache, output, workers):
    artifacts = read_json(cache)
    with RECEIPTS.open(encoding='utf-8', newline='') as stream:
        signatures = {(row['family'], int(row['shard'])): row for row in DictReader(stream)}
    tasks = []
    for job in matrix(design)['include']:
        family, shard = job['family'], job['shard']
        if design.FAMILIES[family].qualified:
            tasks.append((family, shard, signatures[family, shard], artifacts[f'history-repair-shard-{family}-{shard}']))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = [row for result in pool.map(examine, tasks) for row in result]
    groups = defaultdict(list)
    for row in rows:
        groups[row['family'], row['law']].append(row)
    cells = []
    for (family, law), sample in sorted(groups.items()):
        if sorted(row['draw'] for row in sample) != list(design.DRAWS):
            raise ValueError('the support analysis requires the complete original roster')
        totals = {name: sum(row[name] for row in sample) for name in sample[0]
                  if name not in ('family', 'law', 'draw', 'two_use')}
        cells.append(dict(family=family, law=law, draws=len(sample), mean_two_response_use=mean(row['two_use'] for row in sample),
                          **totals))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / 'draws.csv', rows)
    write_csv(output / 'cells.csv', cells)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--workers', default=2, type=int)
    report(**vars(parser.parse_args()))
