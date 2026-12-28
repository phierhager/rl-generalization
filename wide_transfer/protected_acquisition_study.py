"""Compare preserving the information-gathering command and localizing its use."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys
from unittest.mock import patch

from confirmatory.study import file_hash, read_json, write_json
from online_study.__main__ import compressed_records
from wide_transfer import acquired_event_study as previous
from wide_transfer import protected_acquisition_feedback as feedback
from wide_transfer.panel import REGIMES
from wide_transfer.protected_prefix_study import roster
from wide_transfer.reset_role_evaluation import paired_lower
from wide_transfer.triggered_audit_panel import raw_return
from wide_transfer.verify import ROOT


NAMESPACE = 'development-preserve-acquired-observations'
DRAWS, ENGINEERING = tuple(range(1908500, 1909012)), 1909999
ARMS = 'acquired_full', 'protected_acquisition', 'focused_acquisition'
BUILDERS = dict(zip(ARMS, (feedback.comparison, feedback.protected, feedback.focused), strict=True))
FAMILIES, SHARDS = previous.FAMILIES, previous.SHARDS
LATE, EARLY, PHASES = previous.LATE, previous.EARLY, previous.PHASES
MEMORY_FAMILY = previous.MEMORY_FAMILY
LIFT_TAIL = previous.LIFT_TAIL
CONFIGURATION = dict(ARMS=ARMS, BUILDERS=BUILDERS, LIFT_TAIL=LIFT_TAIL)
LOCK = ROOT/'wide_transfer'/'protected-acquisition-development-lock.json'
SOURCES = ('.github/workflows/wide-transfer-protected-acquisition.yml', 'WIDE_TRANSFER_PROTECTED_ACQUISITION_DEVELOPMENT.md',
           'wide_transfer/protected_acquisition_feedback.py', 'wide_transfer/protected_acquisition_study.py',
           'wide_transfer/acquired-event-development-verdict.json')


def regimes(family):
    return previous.regimes(family)


def first_evidence(ledger):
    first = ledger['receipt']['attempts'][0]['fitted']
    resets = first['acquisition_fit_resets']
    labels = first['acquisition_fit_label_reads']
    return dict(initial_labels_per_reset=labels/resets if resets else 0.,
                initial_acquisition_protected=bool(first['protected_readings']), initial_acquisition_focused=first['focused_reading'] is not None)


class Evaluation(previous.Evaluation):
    def case(self, family, law, draw):
        with patch.multiple(previous, **CONFIGURATION):
            row = super().case(family, law, draw)
        if self.families[family].qualified:
            for ledger in row['arms'].values():
                measured = first_evidence(ledger)
                for score in ledger['scores'].values():
                    score.update(measured)
        return row

    def aggregate(self, family, law, rows):
        with patch.multiple(previous, **CONFIGURATION):
            cells = super().aggregate(family, law, rows)
        if not FAMILIES[family].qualified:
            return cells
        span = previous.ceiling(family, law)-previous.floor(family, law)
        for cell in cells:
            arm, phase = cell['arm'], cell['phase']
            scores = [row['arms'][arm]['scores'][phase] for row in rows]
            for key in ('initial_labels_per_reset', 'initial_acquisition_protected', 'initial_acquisition_focused'):
                cell[key] = sum(score[key] for score in scores)/len(scores)
            if arm != ARMS[1] or phase not in LATE or law not in REGIMES:
                continue
            baseline = [row['arms'][ARMS[0]]['scores'][phase] for row in rows]
            labels = [a['initial_labels_per_reset']-b['initial_labels_per_reset'] for a, b in zip(scores, baseline, strict=True)]
            gains = [a['offered_value']-b['offered_value'] for a, b in zip(scores, baseline, strict=True)]
            cell.update(label_delivery_lift=sum(labels)/len(labels),
                        protected_gain_lift_lower=paired_lower(gains, LIFT_TAIL)/span)
        return cells


PANEL = Evaluation(NAMESPACE, FAMILIES, regimes, previous.construct, previous.reference, previous.witness,
                   previous.floor, raw_return, previous.ceiling, nominations=previous.NOMINATIONS)


def validate(row, identity):
    with patch.multiple(previous, PANEL=PANEL, **CONFIGURATION):
        previous.validate(row, identity)
    if not FAMILIES[identity[0]].qualified:
        return
    for arm, ledger in row['arms'].items():
        expected = first_evidence(ledger)
        if any(score[key] != value for score in ledger['scores'].values() for key, value in expected.items()):
            raise ValueError('initial label counts must agree with the actual fitting receipt')
        for attempt in ledger['receipt']['attempts']:
            measured = attempt['fitted']
            if not measured.get('acquired') or not previous.event.event_policy(attempt['rules']):
                continue
            readings = {key[1] for key, _ in attempt['rules'][1:]}
            if readings.intersection(measured['protected_readings']):
                raise ValueError('the tested policy must retain its evidence-producing command')
            if arm == ARMS[-1] and readings != {measured['focused_reading']}:
                raise ValueError('the focused candidate must change decisions at one public reading')


def verdict(cells, memory):
    primary = {(cell['family'], cell['regime'], cell['phase']): cell for cell in cells
               if cell['qualified'] and cell['arm'] == ARMS[-1]}
    protective = [cell for cell in cells if cell['arm'] == ARMS[1] and cell['family'] == memory
                  and cell['regime'] == 'stationary' and cell['phase'] in LATE]
    stationary = [primary[memory, 'stationary', phase] for phase in LATE]
    objective = [primary[memory, 'objective', phase] for phase in LATE]
    gates = dict(label_delivery=all(cell['label_delivery_lift'] >= .20 for cell in protective),
                 protected_lift=all(cell['protected_gain_lift_lower'] > 0. for cell in protective),
                 focused_lift=all(cell['lift_protected_acquisition_lower'] >= .05 for cell in stationary),
                 stationary_gain=all(cell['oracle_80'] and cell['risk_pass'] for cell in stationary),
                 objective_recertification=all(cell['risk_pass'] and cell['fresh_acquisition_lower'] >= .35 for cell in objective),
                 preservation=all(cell['lift_acquired_full_lower'] >= -.05 for (family, law, phase), cell in primary.items()
                                  if family != memory and law in REGIMES and phase in LATE),
                 unconditional_safety=all(cell['unconditional_pass'] for (_, _, phase), cell in primary.items() if phase in LATE),
                 stationary_alarms=all(primary[family, 'stationary', 'final']['false_alarm_upper'] <= .05
                                       for family, spec in FAMILIES.items() if spec.qualified),
                 refusal=all(cell['control_pass'] for cell in cells if not cell['qualified']))
    return dict(gates=gates, passed=all(gates.values()))


def manifest():
    return dict(previous=previous.lock(), sources={name: file_hash(ROOT/name) for name in SOURCES})


def lock():
    if read_json(LOCK) != manifest():
        raise ValueError('the protected-acquisition development registration changed')
    return file_hash(LOCK)


def matrix(_registration=None):
    lock()
    return dict(include=[dict(family=name, shard=shard) for name, count in SHARDS.items() for shard in range(count)])


def evaluate(identity):
    row = PANEL.case(*identity)
    validate(row, identity)
    return row


def generate(family, shard, destination, engineering, workers):
    signature = lock()
    identities = tuple(roster(sys.modules[__name__], family, shard, engineering=engineering))
    destination.mkdir(parents=True, exist_ok=True)
    path = destination/f'{family}-{shard}.jsonl.gz'
    with ProcessPoolExecutor(max_workers=workers) as pool, compressed_records(path) as emit:
        for row in pool.map(evaluate, identities, chunksize=1):
            emit(row)
    write_json(path.with_suffix('.json'), dict(lock=signature, sha256=file_hash(path), rows=len(identities)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    operations = parser.add_subparsers(dest='operation', required=True)
    operations.add_parser('matrix')
    runner = operations.add_parser('generate')
    runner.add_argument('--family', choices=FAMILIES, required=True)
    runner.add_argument('--shard', type=int, required=True)
    runner.add_argument('--engineering', action='store_true')
    runner.add_argument('--workers', type=int, default=2)
    runner.add_argument('--output', type=Path, required=True)
    family_runner = operations.add_parser('family-report')
    family_runner.add_argument('--family', choices=FAMILIES, required=True)
    for option in (family_runner, operations.add_parser('assemble')):
        option.add_argument('--source', type=Path, required=True)
        option.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    registration = sys.modules[__name__]
    if args.operation == 'matrix':
        print(json.dumps(matrix()))
    elif args.operation == 'generate':
        generate(args.family, args.shard, args.output, args.engineering, args.workers)
    elif args.operation == 'family-report':
        previous.shared.family_report(registration, args.family, args.source, args.output)
    else:
        reports = previous.reports
        with patch.multiple(reports, DRAWS=DRAWS, ARMS=ARMS, matrix=matrix, verdict=verdict):
            reports.assemble(registration, args.source, args.output)
