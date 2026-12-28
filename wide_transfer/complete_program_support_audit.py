"""Measure decision displacement after replaying authenticated learned programs."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import partial
import gzip
import json
from pathlib import Path
from statistics import mean
from unittest.mock import patch

from confirmatory.study import file_hash, read_json, write_csv
from wide_transfer import evidence_selected_control as evidence
from wide_transfer import first_disagreement_comparison as protection
from wide_transfer import live_complete_program_discovery as design
from wide_transfer.lease_retention_tasks import DRIVE
from wide_transfer.scope_monitor_tasks import SECURE
from wide_transfer.verified_native_routing_support import signature


ASSESS, PER_CONDITION = 32, 16
TYPES = 'raw', 'whole', 'effect'
programs, live = design.programs, design.live


def tape(trial):
    words, commands = evidence.words_and_commands(trial, include_terminal=True)
    return words[:-1], commands


def canonical(family, descriptor, commands, law):
    if family == design.NATIVE:
        physical = (DRIVE[command == SECURE] if law == 'actions' and command in DRIVE else command for command in commands)
        return descriptor, tuple(programs.PublicCribbage.options.index(command) for command in physical)
    template, permutation = divmod(descriptor, 24 * 24)
    people, stages = divmod(permutation, 24)
    people, stages = programs.ASSIGNMENTS[people], programs.ASSIGNMENTS[stages]
    sequence = tuple(people[programs.COMMANDS.index(command)] for command in commands)
    return template, tuple(sequence[stages.index(stage)] for stage in range(len(sequence)))


def decisions(path, family, law):
    width = len(programs.PROGRAMS[family][0])
    profile, presses, raw, whole, effect = None, [], [], [], []
    for word, command in zip(*path, strict=True):
        state = programs.reading(family, word)
        if state is None:
            continue
        descriptor, stage = state
        if stage == 0:
            profile, presses = descriptor, []
        if descriptor != profile or len(presses) != stage:
            raise ValueError('support requires the complete executed commitment structure')
        presses.append(command)
        raw.append((word, command))
        if stage == width - 1:
            whole.append((profile, tuple(presses)))
            effect.append(canonical(family, profile, presses, law))
    if len(whole) != programs.LOTS[family]:
        raise ValueError('each support replay must contain the full collection of lots')
    return dict(raw=tuple(raw), whole=tuple(whole), effect=tuple(effect))


def training(expected):
    family, law, draw = expected['family'], expected['law'], expected['draw']
    captures, admissions = [], []
    original = evidence.Trials.sample

    def record(trials, actor, stage):
        start = trials.world.spent
        result = original(trials, actor, stage)
        if result is not None and stage.startswith('complete_program_'):
            captures.append((start, trials.world.spent, tape(result[0])))
        return result

    class Tap(design.Attempt):
        def admitted(self, active, proposal, proof, ordinary, floor):
            super().admitted(active, proposal, proof, ordinary, floor)
            admissions.append(proposal[2])

    monitor = design.frozen.monitor.watch(live.monitor, [], withdraw=True)
    with (patch.multiple(live, panel=design.disclosed, Attempt=partial(Tap, aligned=family == design.RELAY),
                         restore=design.restore, monitor=monitor),
          patch.object(design.parent.reserve, 'NAMESPACE', design.NAMESPACE), patch.object(evidence.Trials, 'sample', record)):
        header, trace = design.parent.reserve.collect((family, law, draw), design.parent.reserve.LEARNED)
    if ({key: value for key, value in expected.items() if key != 'arms'} != header
            or signature(trace) != signature(expected['arms'][design.PRIMARY])):
        raise ValueError('the protected fit and operating trace must match the signed source exactly')
    trials = [trial for trial in trace['trials'] if trial['approval']]
    if len(trials) != len(admissions) or not trace['scores']['final']['active']:
        raise ValueError('the replayable final policy must have a matching authenticated admission')
    stop = header['clocks']['final']
    finish, index = max((trial['finish'], i) for i, trial in enumerate(trials) if trial['finish'] <= stop)
    return admissions[index], captures, header['switch'], finish


def measure(expected):
    family, law, draw = expected['family'], expected['law'], expected['draw']
    rules, histories, switch, finish = training(expected)
    bins = {key: {kind: set() for kind in TYPES} for key in ('before_edit', 'current_edit', 'all_fit')}
    counts = dict(before_edit=0, current_edit=0, all_fit=0)
    for start, stop, path in histories:
        if stop > finish or start < switch < stop:
            continue
        later = start >= switch
        recorded = decisions(path, family, law if later else 'stationary')
        for phase in ('current_edit' if later else 'before_edit', 'all_fit'):
            counts[phase] += 1
            for kind in TYPES:
                bins[phase][kind].update(recorded[kind])

    def assess(trials, _capability):
        reference = design.disclosed.reference(trials.world)
        actor = design.restore(None, reference, trials.span - 1, rules, evidence=True)
        return [(decisions(tape(trial), family, law), score) for trial, score in trials.gather(actor, ASSESS, 'complete_support')]

    evaluation, charge = protection.protected(design.disclosed, family, law, f'complete-program-support:{family}:{draw}',
                                               ASSESS, assess)
    floor = design.disclosed.FAMILIES[family].baseline
    width = design.disclosed.ceiling(family, law) - floor
    output = []
    for phase, support in bins.items():
        if counts[phase] == 0:
            continue
        row = dict(family=family, law=law, draw=draw, fit=phase, episodes=counts[phase], assesses=ASSESS,
                   gain=(mean(payout for _, payout in evaluation) - floor) / width, protected_assessment_charge=charge,
                   signed_trace=signature(expected['arms'][design.PRIMARY]))
        for kind, observed in support.items():
            departures = [sum(choice not in observed for choice in recorded[kind]) for recorded, _ in evaluation]
            row[f'{kind}_total'] = sum(len(recorded[kind]) for recorded, _ in evaluation)
            row[f'{kind}_unseen'] = sum(departures)
            row[f'{kind}_episodes_with_unseen'] = sum(count > 0 for count in departures)
        output.append(row)
    return output


def registered_sources(root):
    verified = read_json(root / 'verification.json')
    if verified['registration'] != design.lock() or verified['shards'] != 40 or verified['matched_draws'] != 640:
        raise ValueError('the support audit depends on the complete verified learned-program study')
    families = {family: design.disclosed.NOMINATIONS[family] for family in (design.RELAY, design.NATIVE)}
    selected = []
    with (root / 'signed-sources.csv').open(newline='', encoding='utf-8') as stream:
        for record in csv.DictReader(stream):
            if families.get(record['task']) != record['law']:
                continue
            name = f"{record['task']}-{record['law']}-{record['shard']}.jsonl.gz"
            source = root / 'source' / name
            if file_hash(source) != record['sha256']:
                raise ValueError('each decision replay must use the signed compressed source')
            with gzip.open(source, 'rt', encoding='utf-8') as payload:
                selected.extend(row for line in payload if (row := json.loads(line))['draw'] in design.DRAWS[:PER_CONDITION])
    if {(row['family'], row['law'], row['draw']) for row in selected} != {
            (family, law, draw) for family, law in families.items() for draw in design.DRAWS[:PER_CONDITION]}:
        raise ValueError('require the complete prespecified first identities in both nominated edits')
    return sorted(selected, key=lambda row: (row['family'], row['draw']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verified', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for replay in pool.map(measure, registered_sources(args.verified)) for row in replay])
