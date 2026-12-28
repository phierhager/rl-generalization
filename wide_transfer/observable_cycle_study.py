"""Compare clock indexing with a cyclic state recovered from public trajectories."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path
import sys
from unittest.mock import patch

from confirmatory.study import file_hash, read_json, write_json
from online_study.__main__ import compressed_records
from wide_transfer import acquired_event_study as base
from wide_transfer import observable_cycle_feedback as cycles
from wide_transfer import protected_acquisition_study as previous
from wide_transfer.panel import REGIMES
from wide_transfer.protected_prefix_study import roster
from wide_transfer.stochastic_effects import lower_event
from wide_transfer.triggered_audit_panel import raw_return
from wide_transfer.verify import ROOT


NAMESPACE = 'development-observable-cyclic-state'
DRAWS, ENGINEERING = tuple(range(1911000, 1911512)), 1911999
ARMS = 'focused_background', 'cyclic_clock', 'cyclic_observed'
BUILDERS = dict(zip(ARMS, (cycles.fallback_builder.focused, partial(cycles.fit, observe=False),
                          partial(cycles.fit, observe=True)), strict=True))
FAMILIES, SHARDS = previous.FAMILIES, previous.SHARDS
LATE, EARLY, PHASES = previous.LATE, previous.EARLY, previous.PHASES
MEMORY_FAMILY = base.external.CONTINUOUS_FAMILY
CONFIG = dict(ARMS=ARMS, BUILDERS=BUILDERS, LIFT_TAIL=previous.LIFT_TAIL)
LOCK = ROOT/'wide_transfer'/'observable-cycle-development-lock.json'
SOURCES = ('.github/workflows/wide-transfer-observable-cycle.yml', 'WIDE_TRANSFER_OBSERVABLE_CYCLE_DEVELOPMENT.md',
           'wide_transfer/observable_cycle_feedback.py', 'wide_transfer/observable_cycle_study.py',
           'wide_transfer/protected-acquisition-development-verdict.json')


def regimes(family):
    return previous.regimes(family)


def cycle_policy(rules):
    return bool(rules and rules[0][0][0] == cycles.TAG)


def cycle_scope(ledger, clock, switch, active):
    fits = [attempt for attempt in ledger['receipt']['attempts'] if attempt['finish'] <= clock]
    approved = [attempt for attempt in fits if attempt['approved']]
    live = active and cycle_policy(approved[-1]['rules'])
    return dict(cycle_fits=sum(bool(attempt['fitted'].get('detected_period')) for attempt in fits),
                cycle_active=bool(live), fresh_cycle=bool(live and approved[-1]['start'] >= switch))


class Evaluation(base.Evaluation):
    def case(self, family, law, draw):
        with patch.multiple(base, **CONFIG), patch.object(base.event, 'control', cycles.control):
            row = super().case(family, law, draw)
        if self.families[family].qualified:
            for ledger in row['arms'].values():
                for phase, clock in zip(PHASES, (*row['clocks'], row['early_clock']), strict=True):
                    score = ledger['scores'][phase]
                    score.update(cycle_scope(ledger, clock, row['switch'], score['active']))
        return row

    def aggregate(self, family, law, rows):
        with patch.multiple(base, **CONFIG):
            cells = super().aggregate(family, law, rows)
        if not FAMILIES[family].qualified:
            return cells
        for cell in cells:
            arm, phase = cell['arm'], cell['phase']
            scores = [row['arms'][arm]['scores'][phase] for row in rows]
            cell.update({key: sum(score[key] for score in scores) for key in ('cycle_fits', 'cycle_active', 'fresh_cycle')})
            if arm == ARMS[-1] and phase in LATE and law in REGIMES:
                cell['fresh_cycle_lower'] = lower_event(cell['fresh_cycle'], len(scores), previous.LIFT_TAIL)
        return cells


PANEL = Evaluation(NAMESPACE, FAMILIES, regimes, base.construct, base.reference, base.witness, base.floor,
                   raw_return, base.ceiling, nominations={MEMORY_FAMILY: 'dynamics'})


def validate(row, identity):
    with patch.object(base.reports, 'ARMS', ARMS), patch.object(base.shared, 'verify', base.previous.verify_receipt):
        base.reports.validate(PANEL, row, identity)
    if not FAMILIES[identity[0]].qualified:
        return
    for arm, ledger in row['arms'].items():
        if not ledger['receipt']['cumulative_watch']:
            raise ValueError('phase comparisons must share the cumulative monitoring rule')
        for phase, clock in zip(PHASES, (*row['clocks'], row['early_clock']), strict=True):
            score = ledger['scores'][phase]
            chronology = cycle_scope(ledger, clock, row['switch'], score['active'])
            if any(score[key] != value for key, value in chronology.items()):
                raise ValueError('cycle counters must reproduce from the signed receipt')
        for attempt in ledger['receipt']['attempts']:
            rules = attempt['rules']
            if cycle_policy(rules) and (rules[0][0][-1] != (arm == ARMS[-1]) or not attempt['fitted']['cyclic_fit_sha256']):
                raise ValueError('a fitted cycle must follow its registered source of phase')
    fits = [row['arms'][arm]['receipt']['attempts'][0]['fitted'] for arm in ARMS[1:]]
    evidence = ('detected_period', 'cyclic_fit_sha256', 'validated_transitions', 'validation_transitions', 'global_options')
    if any(fits[0].get(key) != fits[1].get(key) for key in evidence):
        raise ValueError('both cyclic arms must have the same initial public phase model and waveform bank')


def verdict(cells, absorber):
    primary = {(cell['family'], cell['regime'], cell['phase']): cell for cell in cells
               if cell['qualified'] and cell['arm'] == ARMS[-1]}
    targets = [primary[absorber, law, phase] for law in REGIMES for phase in LATE]
    stationary = [primary[absorber, 'stationary', phase] for phase in LATE]
    repaired = [primary[absorber, law, phase] for law in ('dynamics', 'objective') for phase in LATE]
    gates = dict(absorber_gain_safety=all(cell['oracle_80'] and cell['risk_pass'] for cell in targets),
                 phase_lift=all(cell['lift_cyclic_clock_lower'] >= .25 for cell in stationary),
                 recertification=all(cell['fresh_cycle_lower'] >= .50 for cell in repaired),
                 preservation=all(cell['lift_focused_background_lower'] >= -.05 for (family, law, phase), cell in primary.items()
                                  if family != absorber and law in REGIMES and phase in LATE),
                 unconditional_safety=all(cell['unconditional_pass'] for (_, _, phase), cell in primary.items() if phase in LATE),
                 stationary_alarms=all(primary[family, 'stationary', 'final']['false_alarm_upper'] <= .05
                                       for family, spec in FAMILIES.items() if spec.qualified),
                 refusal=all(cell['control_pass'] for cell in cells if not cell['qualified']))
    return dict(gates=gates, ordinary_90_at_both_clocks=sum(all(primary[absorber, law, phase]['oracle_90']
                    and primary[absorber, law, phase]['risk_pass'] for phase in LATE) for law in REGIMES), passed=all(gates.values()))


def manifest():
    return dict(previous=previous.lock(), sources={name: file_hash(ROOT/name) for name in SOURCES})


def lock():
    if read_json(LOCK) != manifest():
        raise ValueError('the observed-cycle development registration changed')
    return file_hash(LOCK)


def matrix(_registration=None):
    lock()
    return dict(include=[dict(family=name, shard=shard) for name, count in SHARDS.items() for shard in range(count)])


def evaluate(identity):
    row = PANEL.case(*identity)
    validate(row, identity)
    return row


def generate(family, shard, output, engineering, workers):
    seal = lock()
    identities = tuple(roster(sys.modules[__name__], family, shard, engineering=engineering))
    output.mkdir(parents=True, exist_ok=True)
    path = output/f'{family}-{shard}.jsonl.gz'
    with ProcessPoolExecutor(max_workers=workers) as pool, compressed_records(path) as emit:
        for row in pool.map(evaluate, identities, chunksize=1):
            emit(row)
    write_json(path.with_suffix('.json'), dict(lock=seal, sha256=file_hash(path), rows=len(identities)))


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
        base.shared.family_report(registration, args.family, args.source, args.output)
    else:
        with patch.multiple(base.reports, DRAWS=DRAWS, ARMS=ARMS, matrix=matrix, verdict=verdict):
            base.reports.assemble(registration, args.source, args.output)
