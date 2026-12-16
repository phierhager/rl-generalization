"""Audit discovery, action support, fit, exposure, and recertification on the frozen panel."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from statistics import mean
from zipfile import ZipFile
import gzip
import json

from confirmatory.study import file_hash, read_json, write_csv
from wide_transfer import context_repair_panel as design
from wide_transfer.context_balanced_probes import cue_feature
from wide_transfer.context_repair import ARMS
from wide_transfer.context_repair_study import matrix, roster
from wide_transfer.context_repair_tasks import direction_command
from wide_transfer.guarded_transfer import OPERATIONAL
from wide_transfer.reset_role_evaluation import schedule


LAWS = ('dynamics', 'aliased', 'misdirected')


def late_contrasts(receipt, ready, required):
    counts, observed = Counter(), []
    for cue, _assignment, fold, history, action, _trial in receipt['interventions']:
        if cue == ready and history is not None:
            pulse = cue_feature(history, required)
            if pulse is not None:
                counts[pulse, action, fold] += 1
                observed.append((pulse, history))
    sufficient = {pulse for pulse, needed in required.items()
                  if all(counts[pulse, command, fold] >= 2 for command in (None, needed) for fold in (0, 1))}
    return counts, observed, sufficient


def mapped_directions(repair, ready, required, observed):
    fitted = repair['candidate']
    rules = {cue: (frozenset(signals), dict(actions)) for cue, signals, actions in fitted[1]} if fitted else {}
    if ready not in rules:
        return set()
    signals, commands = rules[ready]
    return {pulse for pulse, history in observed if commands.get(cue_feature(history, signals)) == required[pulse]}


def case(row):
    family, law, draw = (row[key] for key in ('family', 'regime', 'draw'))
    task = design.MECHANISMS[family]
    ready = task.ready
    required = {token: direction_command(index) for index, token in enumerate(task.readings)}
    for arm in ARMS:
        ledger = row['arms'][arm]
        finished = row['clocks'][-1]
        score = ledger['scores']['final']
        repair = ledger['repair']
        launch = ledger['initial_proof']
        fitted = (repair is not None and row['switch'] <= repair['start']
                  and ledger['budget']['fit_finished'] <= finished)
        result = dict(family=family, law=law, draw=draw, arm=arm, completed_fit=fitted, recertified=False,
                      initial_approved=bool(launch and launch['approved']), active=score['active'],
                      post_edit_alarm=any(row['switch'] <= event['time'] <= finished for event in ledger['alarms']),
                      passive_cue=False, targeted=False, reached=False, public_signal_reached=False,
                      support_one=False, support_both=False,
                      fitted_both=False, scoped_both=False, scope_saw_loss=False,
                      gain_test_crossed=False, harm_test_crossed=False, trial_charge=0,
                      offered_value=score['offered_value'],
                      two_response_use=OPERATIONAL * score['guarded']['two_responses'],
                      three_response_use=OPERATIONAL * score['guarded']['three_responses'])
        if fitted:
            receipt = repair['history_log']
            contrasts, observed, supported = late_contrasts(receipt, ready, required)
            correct = mapped_directions(repair, ready, required, observed)
            scope = repair['scope_fit']
            checked = ({command for (cue, _role), command, _evidence, _last in scope['permissions'][1] if cue == ready}
                       if scope else set())
            audit = repair['audit_log']
            progress = bool(audit and audit['start'] <= finished)
            result.update(passive_cue=any(ready in (initial, *(step[2][0] for step in steps))
                                          for initial, steps, _ in receipt['discovery']),
                          targeted=ready in receipt['selected'],
                          reached=any(entry[0] == ready and entry[3] is not None for entry in receipt['interventions']),
                          public_signal_reached=bool(contrasts),
                          support_one=bool(supported), support_both=supported == set(required),
                          fitted_both=correct == set(required), scoped_both=set(required.values()) <= checked,
                          scope_saw_loss=bool(scope and repair['proof']['scope_losses']),
                          audit_started=progress,
                          recertified=repair['approved'] and repair['finish'] <= finished,
                          trial_charge=ledger['budget']['fit_finished'] - repair['history_start'])
            if progress:
                result.update(gain_test_crossed=audit['first_gain'] is not None and audit['first_gain'] <= finished,
                              harm_test_crossed=audit['first_harm'] is not None and audit['first_harm'] <= finished)
        else:
            result['audit_started'] = False
        yield result


def registered_cases(panel, methods, family, shard, metadata):
    source = Path(metadata['path'])
    if source.stat().st_size != metadata['bytes'] or file_hash(source) != metadata['sha256']:
        raise ValueError('the source archive failed its published SHA-256 check')
    base = f'{family}-{shard}.jsonl'
    with ZipFile(source) as zipped:
        if set(zipped.namelist()) != {f'{base}.gz', f'{base}.json'} or len(zipped.namelist()) != 2:
            raise ValueError('the source archive changed its registered data members')
        payload = zipped.read(f'{base}.gz')
        receipt = json.loads(zipped.read(f'{base}.json'))
    if receipt['sha256'] != sha256(payload).hexdigest() or receipt['lock'] != panel.lock():
        raise ValueError('the diagnostic needs the original registered payload')
    missing = set(roster(panel, family, shard))
    if len(missing) != receipt['rows']:
        raise ValueError('the original archive receipt changed its sample count')
    with gzip.open(BytesIO(payload), 'rt', encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            identity = row['family'], row['regime'], row['draw']
            missing.remove(identity)
            seed = f'{panel.NAMESPACE}:{family}:{row["draw"]}'
            edit, clocks = schedule(seed)
            if row['switch'] != edit or tuple(row['clocks']) != clocks or set(row['arms']) != set(methods):
                raise ValueError('a recorded case changed its comparison or clocks')
            yield row
    if missing:
        raise ValueError('the diagnostic omitted registered draws')


def examine(work):
    return [result for row in registered_cases(design, ARMS, *work) if row['regime'] in LAWS for result in case(row)]


def report(cache, output, workers):
    artifacts = read_json(cache)
    work = [(j['family'], j['shard'], artifacts[f'context-repair-shard-{j["family"]}-{j["shard"]}'])
            for j in matrix(design)['include'] if design.FAMILIES[j['family']].qualified]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        draws = [row for batch in pool.map(examine, work) for row in batch]
    groups = defaultdict(list)
    for row in draws:
        groups[row['family'], row['law'], row['arm']].append(row)
    cells = []
    for (family, law, arm), rows in sorted(groups.items()):
        if sorted(row['draw'] for row in rows) != list(design.DRAWS):
            raise ValueError('the comparison needs the complete family, law, and arm roster')
        columns = {name: sum(row[name] for row in rows) for name, value in rows[0].items() if type(value) is bool}
        averages = {name: mean(row[name] for row in rows)
                    for name in ('trial_charge', 'offered_value', 'two_response_use', 'three_response_use')}
        cells.append(dict(family=family, law=law, arm=arm, draws=len(rows), **columns, **averages))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / 'draws.csv', draws)
    write_csv(output / 'cells.csv', cells)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--workers', default=2, type=int)
    report(**vars(parser.parse_args()))
