"""Replay signed ordered-policy admissions and measure unseen complete decisions."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from csv import DictReader
import gzip
import json
from pathlib import Path
from statistics import mean
from unittest.mock import patch

from confirmatory.study import file_hash, read_json, write_csv
from wide_transfer import evidence_selected_control as receipts
from wide_transfer import first_disagreement_comparison as protection
from wide_transfer import inferred_complete_programs as baseline
from wide_transfer import live_ordered_program_development as design
from wide_transfer import live_ordered_policy_credit as service
from wide_transfer import ordered_policy_credit as ordered
from wide_transfer import ordered_program_live_preview as registered
from wide_transfer.sparse_command_readback import chunks, events
from wide_transfer.verified_native_routing_support import signature


FIRST, ASSESS = 16, 16
SUPPORT = 'reading_action', 'stage_action', 'complete_program'
FITTING_STAGES = 'ordered_program_readback', 'ordered_program_fit'


def decisions(tape, layout):
    row, = events((tape,), layout.idle)
    blocks = chunks((row,), layout.length)
    return dict(reading_action=tuple(row),
                stage_action=tuple((stage, action) for block in blocks for stage, (_, action) in enumerate(block)),
                complete_program=tuple((block[0][0], tuple(action for _, action in block)) for block in blocks))


def verified_subset(root):
    proof = read_json(root / 'verification.json')
    if (proof['registration'] != design.lock() or proof['shards'] != len(design.matrix())
            or proof['matched_draws'] != sum(len(design.roster(job['task'], job['law'], job['shard'])) for job in design.matrix())
            or proof['histories'] != proof['byte_exact'] or not proof['report']):
        raise ValueError('support attribution requires the complete authenticated ordered comparison')
    nominated = {family: design.NOMINATIONS[family] for family in design.ORDERED_FAMILIES}
    wanted = set(design.DRAWS[:FIRST])
    selected = []
    with (root / 'signed-sources.csv').open(newline='', encoding='utf-8') as stream:
        for record in DictReader(stream):
            family, law, shard = record['task'], record['law'], int(record['shard'])
            if nominated.get(family) != law:
                continue
            source = root / 'source' / f'{family}-{law}-{shard}.jsonl.gz'
            if file_hash(source) != record['sha256']:
                raise ValueError('the compressed support source must match its authenticated receipt')
            with gzip.open(source, 'rt', encoding='utf-8') as capture:
                selected.extend(row for line in capture if (row := json.loads(line))['draw'] in wanted)
    expected = {(family, law, draw) for family, law in nominated.items() for draw in wanted}
    if len(selected) != len(expected) or {(row['family'], row['law'], row['draw']) for row in selected} != expected:
        raise ValueError('all prespecified support histories are required exactly once')
    return sorted(selected, key=lambda row: (row['family'], row['draw']))


def engineering_subset(path):
    rows = read_json(path)
    signatures = {f"{row['family']}:{row['law']}": signature(row) for row in rows}
    if len(signatures) != len(rows) or signatures != read_json(design.FIXTURE):
        raise ValueError('engineering support requires the full reserved trace fixture')
    return [row for row in rows if row['family'] in design.ORDERED_FAMILIES and row['law'] == design.NOMINATIONS[row['family']]]


def replay(expected):
    identity = expected['family'], expected['law'], expected['draw']
    captured, rules = [], []
    sample = receipts.Trials.sample

    def record(trials, actor, stage):
        start = trials.world.spent
        result = sample(trials, actor, stage)
        if result is not None and (stage in FITTING_STAGES or stage.startswith(('ordered_program_', 'inferred_archive_'))):
            captured.append((start, trials.world.spent, stage, baseline.trace(result[0])))
        return result

    class Attempt(service.Attempt):
        def admitted(self, active, candidate, proof, ordinary, floor):
            super().admitted(active, candidate, proof, ordinary, floor)
            rules.append(candidate[2])

    with patch.object(service, 'Attempt', Attempt), patch.object(receipts.Trials, 'sample', record):
        header, trace = service.collect(design.previous, identity, design.PRIMARY, registered.NAMESPACE)
    if (header != {key: value for key, value in expected.items() if key != 'arms'}
            or signature(trace) != signature(expected['arms'][design.PRIMARY])):
        raise ValueError('the support replay must reproduce the signed primary trace')
    return trace, captured, rules


def measure(expected):
    family, law, draw = expected['family'], expected['law'], expected['draw']
    trace = expected['arms'][design.PRIMARY]
    switch, final = expected['switch'], expected['clocks']['final']
    row = dict(family=family, law=law, draw=draw, active=trace['scores']['final']['active'], receipt=signature(trace))
    if not row['active']:
        return [dict(row, fresh_ordered=False)]
    trials = [(index, trial) for index, trial in enumerate(r for r in trace['trials'] if r['approval'])
              if trial['finish'] <= final]
    index, fresh = max(trials, key=lambda item: item[1]['finish'])
    ordered_starts = {event['start'] for event in trace['binding_events'] if event.get('ordered_nomination')}
    if fresh['start'] < switch or fresh['start'] not in ordered_starts:
        return [dict(row, fresh_ordered=False)]
    _, captures, rules = replay(expected)
    signature_rule = rules[index][0][0]
    if tuple(signature_rule[:2]) != (service.live.core.TAG, ordered.TAG):
        raise ValueError('an ordered approval must retain the registered executable rule')

    def assess(trials, _capability):
        ref = design.previous.reference(trials.world)
        actor = service.restore(None, ref, trials.span - 1, rules[index], evidence=True)
        records = trials.gather(actor, ASSESS, 'ordered_program_support_assessment')
        if len(records) != ASSESS:
            raise ValueError('independent support assessment requires every protected reset')
        return actor.base.layout, [(baseline.trace(trial), score) for trial, score in records]

    (layout, assessment), charge = protection.protected(design.previous, family, law,
                                                       f'ordered-program-support:{family}:{law}:{draw}', ASSESS, assess)
    decoded = [decisions(tape, layout) for tape, _ in assessment]
    floor = design.FAMILIES[family].baseline
    row = dict(row, fresh_ordered=True, assessed=ASSESS, assessment_charge=charge,
               assessed_gain=(mean(raw for _, raw in assessment) - floor) / (design.previous.ceiling(family, law) - floor))
    usable = [(start, stage, tape) for start, finish, stage, tape in captures
              if finish <= fresh['finish'] and not start < switch < finish]
    banks = {
        'current_fit': [decisions(tape, layout) for start, stage, tape in usable if start >= switch and stage in FITTING_STAGES],
        'current_offers': [decisions(tape, layout) for start, _, tape in usable if start >= switch],
        'all_fit': [decisions(tape, layout) for _, stage, tape in usable if stage in FITTING_STAGES],
    }
    results = []
    for phase, data in banks.items():
        summary = dict(row, source=phase, source_episodes=len(data))
        for kind in SUPPORT:
            support = {choice for tape in data for choice in tape[kind]}
            summary[f'{kind}_total'] = sum(len(tape[kind]) for tape in decoded)
            summary[f'{kind}_unseen'] = sum(choice not in support for tape in decoded for choice in tape[kind])
        results.append(summary)
    return results


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    source = cli.add_mutually_exclusive_group(required=True)
    source.add_argument('--verified', type=Path)
    source.add_argument('--engineering', type=Path)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--workers', type=int, default=4)
    args = cli.parse_args()
    selected = verified_subset(args.verified) if args.verified else engineering_subset(args.engineering)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for results in pool.map(measure, selected) for row in results])
