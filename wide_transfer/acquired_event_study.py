"""Prospectively compare feedback learned from action-acquired evidence."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from unittest.mock import patch

from confirmatory.study import file_hash, read_json, write_json
from online_study.__main__ import compressed_records
from wide_transfer import acquired_event_feedback as acquisition
from wide_transfer import persistent_event_external_panel as external
from wide_transfer import persistent_event_feedback_development as event
from wide_transfer import persistent_event_recovery_development as previous
from wide_transfer import recurrent_archive_transfer_panel as prior
from wide_transfer import recurrent_context_transfer_evaluation as context
from wide_transfer import recurrent_context_transfer_study as reports
from wide_transfer import recurrent_screen_evaluation as screening
from wide_transfer import recurrent_screen_study as shared
from wide_transfer.panel import REGIMES
from wide_transfer.protected_prefix_study import roster
from wide_transfer.reset_role_evaluation import paired_lower
from wide_transfer.stochastic_effects import lower_event
from wide_transfer.triggered_audit_panel import raw_return
from wide_transfer.verify import ROOT


NAMESPACE = 'development-action-acquired-feedback'
DRAWS, ENGINEERING = tuple(range(1907100, 1907356)), 1907999
ARMS = 'frozen_portfolio', 'acquisition_pooled', 'acquisition_retained'
BUILDERS = dict(zip(ARMS, (previous.recovery.build, acquisition.pooled, acquisition.retained), strict=True))
MEMORY_FAMILY = external.MEMORY_FAMILY
REGISTRIES = {MEMORY_FAMILY: external, external.CONTINUOUS_FAMILY: external,
              prior.MEMORY_FAMILY: prior, external.REFUSAL: external}
FAMILIES = {name: registry.FAMILIES[name] for name, registry in REGISTRIES.items()}
SHARDS = {name: 16 if spec.qualified else 4 for name, spec in FAMILIES.items()}
NOMINATIONS = {MEMORY_FAMILY: 'objective'}
LATE, EARLY, PHASES = previous.LATE, event.EARLY, previous.PHASES
LIFT_TAIL = .005 / (2*len(LATE)*len(REGIMES)*3)
LOCK = ROOT/'wide_transfer'/'acquired-event-development-lock.json'
SOURCES = ('.github/workflows/wide-transfer-acquired-event.yml', 'WIDE_TRANSFER_ACQUIRED_EVENT_DEVELOPMENT.md',
           'wide_transfer/acquired_event_feedback.py', 'wide_transfer/acquired_event_study.py',
           'wide_transfer/persistent-event-external-panel-verdict.json')


def regimes(family):
    return REGISTRIES[family].regimes(family)


def construct(family, law, switch, seed):
    return REGISTRIES[family].Episodes(family, law, switch, seed)


def ceiling(family, law):
    return REGISTRIES[family].ceiling(family, law)


def floor(family, law):
    return REGISTRIES[family].enforced_floor(family, law)


def reference(world):
    return REGISTRIES[world.family].reference(world)


def witness(world, law):
    return REGISTRIES[world.family].witness(world, law)


def run(world, reference_policy, seed, enforced_floor, score, _arm, **kwargs):
    return previous.run(world, reference_policy, seed, enforced_floor, score, previous.ARMS[-1], **kwargs)


def acquisition_scope(ledger, clock, switch, active):
    attempts = [entry for entry in ledger['receipt']['attempts'] if entry['finish'] <= clock]
    admitted = [entry for entry in attempts if entry['approved']]
    learned = active and admitted[-1]['fitted'].get('acquired', False) and event.event_policy(admitted[-1]['rules'])
    return dict(learned_acquisition=bool(learned), fresh_acquisition=bool(learned and admitted[-1]['start'] >= switch),
                acquisition_fits=sum(entry['fitted'].get('acquired', False) for entry in attempts))


class Evaluation(context.Evaluation):
    def case(self, family, law, draw):
        with (patch.multiple(context, ARMS=ARMS, BUILDERS=BUILDERS, control=event.control),
              patch.object(screening, 'run', run)):
            row = super().case(family, law, draw)
        if not self.families[family].qualified:
            return row
        for ledger in row['arms'].values():
            for phase, clock in zip(PHASES, (*row['clocks'], row['early_clock']), strict=True):
                score = ledger['scores'][phase]
                score.update(acquisition_scope(ledger, clock, row['switch'], score['active']))
        return row

    def aggregate(self, family, law, rows):
        with patch.multiple(context, ARMS=ARMS, EARLY_TAIL=LIFT_TAIL):
            cells = super().aggregate(family, law, rows)
        if not self.families[family].qualified:
            return cells
        span = ceiling(family, law)-floor(family, law)
        for cell in cells:
            arm, phase = cell['arm'], cell['phase']
            scores = [row['arms'][arm]['scores'][phase] for row in rows]
            cell.update({name: sum(score[name] for score in scores)
                         for name in ('learned_acquisition', 'fresh_acquisition', 'acquisition_fits')})
            if arm != ARMS[-1] or phase not in LATE or law not in REGIMES:
                continue
            for other in ARMS[:-1]:
                differences = [score['offered_value']-row['arms'][other]['scores'][phase]['offered_value']
                               for row, score in zip(rows, scores, strict=True)]
                cell[f'lift_{other}_lower'] = paired_lower(differences, LIFT_TAIL)/span
            cell['fresh_acquisition_lower'] = lower_event(cell['fresh_acquisition'], len(rows), LIFT_TAIL)
        return cells


PANEL = Evaluation(NAMESPACE, FAMILIES, regimes, construct, reference, witness, floor, raw_return, ceiling,
                   nominations=NOMINATIONS)


def validate(row, identity):
    with patch.object(reports, 'ARMS', ARMS), patch.object(shared, 'verify', previous.verify_receipt):
        reports.validate(PANEL, row, identity)
    if not FAMILIES[identity[0]].qualified:
        return
    for ledger in row['arms'].values():
        if not ledger['receipt']['cumulative_watch']:
            raise ValueError('all comparisons must use the frozen cumulative monitor')
        for phase, clock in zip(PHASES, (*row['clocks'], row['early_clock']), strict=True):
            score = ledger['scores'][phase]
            state = acquisition_scope(ledger, clock, row['switch'], score['active'])
            if any(score[key] != value for key, value in state.items()):
                raise ValueError('acquisition and repair counters must follow the signed chronology')
    first = [row['arms'][arm]['receipt']['attempts'][0]['fitted'] for arm in ARMS[1:]]
    shared_evidence = ('discovery_charge', 'global_charge', 'surveyed', 'anchor_charge', 'acquisition_fit_sha256',
                       'event_history_keys', 'event_probes', 'fit_charge', 'groups')
    if any(first[0].get(field) != first[1].get(field) for field in shared_evidence):
        raise ValueError('the two projections must receive the same initial acquisition evidence')


def verdict(cells, memory):
    scored = {(cell['family'], cell['regime'], cell['phase']): cell for cell in cells
              if cell['qualified'] and cell['arm'] == ARMS[-1]}
    stationary = [scored[memory, 'stationary', phase] for phase in LATE]
    shifted = [scored[memory, 'objective', phase] for phase in LATE]
    hits = dict(stationary_gain=all(row['oracle_80'] and row['risk_pass'] for row in stationary),
                stationary_lift=all(row['lift_frozen_portfolio_lower'] >= .15
                                    and row['lift_acquisition_pooled_lower'] >= .10 for row in stationary),
                objective_recertification=all(row['risk_pass'] and row['fresh_acquisition_lower'] >= .35 for row in shifted),
                preservation=all(row['lift_frozen_portfolio_lower'] >= -.05 for (family, law, phase), row in scored.items()
                                 if family != memory and law in REGIMES and phase in LATE),
                unconditional_safety=all(row['unconditional_pass'] for (_, _, phase), row in scored.items() if phase in LATE),
                stationary_alarms=all(scored[family, 'stationary', 'final']['false_alarm_upper'] <= .05
                                      for family, spec in FAMILIES.items() if spec.qualified),
                refusal=all(cell['control_pass'] for cell in cells if not cell['qualified']))
    return dict(gates=hits, passed=all(hits.values()))


def manifest():
    return dict(external=external.lock(), sources={name: file_hash(ROOT/name) for name in SOURCES})


def lock():
    if read_json(LOCK) != manifest():
        raise ValueError('the acquired-event development registration changed')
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
        shared.family_report(registration, args.family, args.source, args.output)
    else:
        with patch.multiple(reports, DRAWS=DRAWS, ARMS=ARMS, matrix=matrix, verdict=verdict):
            reports.assemble(registration, args.source, args.output)
