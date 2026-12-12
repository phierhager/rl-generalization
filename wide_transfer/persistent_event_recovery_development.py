"""Test whether preserving supported history and cumulative monitoring repair the observed failures."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from sys import modules
from unittest.mock import patch

from confirmatory.study import file_hash, read_json, write_json
from online_study.__main__ import compressed_records
from wide_transfer import persistent_event_feedback_development as history
from wide_transfer import persistent_event_recovery as recovery
from wide_transfer import recurrent_context_transfer_study as checks
from wide_transfer import recurrent_failure_budget_development as lifecycle
from wide_transfer import recurrent_failure_budget_receipts as receipts
from wide_transfer import recurrent_screen_evaluation as screening
from wide_transfer import recurrent_screen_study as shared
from wide_transfer.history_repair_study import tuples
from wide_transfer.panel import REGIMES
from wide_transfer.protected_prefix_study import roster
from wide_transfer.reset_role_evaluation import paired_lower
from wide_transfer.verify import ROOT


ARMS = 'initial_history', 'retained_block', 'portfolio_block', 'portfolio_cumulative'
NAMESPACE = 'protected-history-portfolio-recovery-development'
FAMILIES, SHARDS, MEMORY_FAMILY = history.FAMILIES, history.SHARDS, history.MEMORY_FAMILY
DRAWS, ENGINEERING = tuple(range(1881000, 1882024)), 1882999
LATE, PHASES, regimes = history.LATE, history.PHASES, history.regimes
LIFT_TAIL = .005 / (len(history.TARGET_LAWS) * len(LATE) * len(ARMS[:-1]))
EARLY_TAIL = .005 / (8 * len(ARMS) * (len(FAMILIES)-1) * len(history.context.LAWS))
WATCH_TAIL = .005 / len(LATE)
WATCH_LIFT, PRESERVATION = .08, -.025
COUNTS = (*history.COUNTS, 'portfolio_history_fits', 'portfolio_event_fits')
BUILDERS = dict(zip(ARMS, (history.BUILDERS['initial_history'], history.BUILDERS['retained_events'],
                          recovery.build, recovery.build), strict=True))
LOCK = ROOT/'wide_transfer'/'persistent-event-recovery-development-lock.json'
SOURCES = ('.github/workflows/wide-transfer-persistent-event-recovery.yml', 'WIDE_TRANSFER_PERSISTENT_EVENT_RECOVERY.md',
           'wide_transfer/persistent_event_recovery.py', 'wide_transfer/persistent_event_recovery_development.py',
           'wide_transfer/persistent-event-feedback-development-verdict.json')
ORIGINAL_SCOPE = history.event_scope
BRANCH_RECEIPT = ('retained_branch', 'supported_initial_split', 'shared_discovery_charge')


def scope(ledger, moment, switch):
    scopes = [entry['fitted']['retained_branch'] for entry in ledger['receipt']['attempts']
              if entry['finish'] <= moment and 'retained_branch' in entry['fitted']]
    return dict(ORIGINAL_SCOPE(ledger, moment, switch), portfolio_history_fits=scopes.count(False),
                portfolio_event_fits=scopes.count(True))


def run(world, reference, seed, floor, score, arm, **kwargs):
    cumulative = arm == ARMS[-1]
    monitor = recovery.CumulativeLeaseMonitor if cumulative else lifecycle.LeaseMonitor
    with patch.object(lifecycle, 'LeaseMonitor', monitor):
        outcome = lifecycle.run(world, reference, seed, floor, score, arm, **kwargs)
    if not outcome['refused']:
        outcome['cumulative_watch'] = cumulative
    return outcome


def verify_receipt(receipt, *args):
    monitor = recovery.CumulativeLeaseMonitor if receipt['cumulative_watch'] else receipts.LeaseMonitor
    with patch.object(receipts, 'LeaseMonitor', monitor):
        receipts.verify(receipt, *args)


class Evaluation(history.Evaluation):
    def case(self, family, law, draw):
        with (patch.multiple(history, ARMS=ARMS, BUILDERS=BUILDERS, event_scope=scope),
              patch.object(screening, 'run', run)):
            return super().case(family, law, draw)

    def aggregate(self, family, law, rows):
        with patch.multiple(history, ARMS=ARMS, COUNTS=COUNTS, LIFT_TAIL=LIFT_TAIL, EARLY_TAIL=EARLY_TAIL):
            cells = super().aggregate(family, law, rows)
        if (family, law) != (MEMORY_FAMILY, 'objective'):
            return cells
        for cell in cells:
            if cell['arm'] != ARMS[-1] or cell['phase'] not in LATE:
                continue
            phase = cell['phase']
            paired = [int(row['arms'][ARMS[-1]]['scores'][phase]['event_repaired_active'])
                      - int(row['arms'][ARMS[-2]]['scores'][phase]['event_repaired_active']) for row in rows]
            cell['watch_recertification_lift'] = sum(paired)/len(paired)
            cell['watch_recertification_lift_lower'] = paired_lower(paired, WATCH_TAIL)
        return cells


PANEL = Evaluation(NAMESPACE, history.PANEL.families, regimes, history.construct, history.reference, history.witness,
                   history.enforced_floor, history.transfer.raw_return, history.ceiling,
                   nominations=history.PANEL.nominations)


def validate(row, identity):
    with patch.object(checks, 'ARMS', ARMS), patch.object(shared, 'verify', verify_receipt):
        checks.validate(PANEL, row, identity)
    if not PANEL.families[identity[0]].qualified:
        return
    attempts = {}
    for arm, ledger in row['arms'].items():
        if ledger['receipt']['cumulative_watch'] != (arm == ARMS[-1]):
            raise ValueError('the receipt must identify its prespecified deployed monitor')
        attempts[arm] = ledger['receipt']['attempts'][0]
        for phase, clock in zip(PHASES, (*row['clocks'], row['early_clock']), strict=True):
            expected = scope(ledger, clock, row['switch'])
            if any(ledger['scores'][phase][key] != value for key, value in expected.items()):
                raise ValueError('branch and recovery measurements must reproduce from the chronology')
    if attempts[ARMS[-1]] != attempts[ARMS[-2]]:
        raise ValueError('a monitor can affect service only after the common initial candidate and audit')
    portfolio = attempts[ARMS[-2]]
    branch = portfolio['fitted']['retained_branch']
    incumbent = attempts['retained_block' if branch else 'initial_history']
    fitting = {key: value for key, value in portfolio['fitted'].items() if key not in BRANCH_RECEIPT}
    if dict(portfolio, fitted=fitting) != incumbent:
        raise ValueError('the portfolio must reuse the original initial procedure with its exact charges and evidence')


def verdict(cells, memory_family):
    treated = {(cell['family'], cell['regime'], cell['phase']): cell for cell in cells
               if cell['qualified'] and cell['arm'] == ARMS[-1]}
    checkpoints = [(memory_family, law, phase) for law in history.TARGET_LAWS for phase in LATE]
    misses = [item for item in checkpoints if not (treated[item]['oracle_80'] and treated[item]['risk_pass'])]
    restoration = [item for item, cell in treated.items() if item[0] != memory_family and item[1] in REGIMES
                   and item[2] in LATE and cell['gain_lift_initial_history_lower'] < PRESERVATION]
    retained = [phase for phase in LATE if
                treated[memory_family, 'stationary', phase]['gain_lift_retained_block_lower'] < PRESERVATION]
    repaired = [phase for phase in LATE if
                treated[memory_family, 'objective', phase]['event_repaired_active_lower'] < history.RECERTIFIED]
    monitor = [phase for phase in LATE if
               treated[memory_family, 'objective', phase]['watch_recertification_lift_lower'] < WATCH_LIFT]
    harm = [item for item, cell in treated.items() if item[2] in LATE and (
            not cell['unconditional_pass'] or item[1] in REGIMES and not cell['risk_pass'])]
    stationary = [family for family, spec in PANEL.families.items() if spec.qualified
                  and treated[family, 'stationary', 'final']['false_alarm_upper'] > .05]
    refusal = [cell['regime'] for cell in cells if not cell['qualified'] and not cell['control_pass']]
    joint = {phase: {str(target): sum(cell[f'oracle_{target}'] and cell['risk_pass'] for (_, law, moment), cell in
                                    treated.items() if law in REGIMES and moment == phase)
                     for target in (80, 90)} for phase in PHASES}
    return dict(passed=not any((misses, restoration, retained, repaired, monitor, harm, stationary, refusal)),
                gain_misses=misses, previous_history_misses=restoration, retained_history_misses=retained,
                recertification_misses=repaired, cumulative_monitor_misses=monitor,
                harm_misses=harm, stationary_misses=stationary, refusal_misses=refusal, joint_attainment=joint)


def manifest():
    return dict(previous=history.lock(), sources={name: file_hash(ROOT/name) for name in SOURCES})


def lock():
    if read_json(LOCK) != manifest():
        raise ValueError('the agreed portfolio and monitor comparison changed')
    return file_hash(LOCK)


def matrix(_design=None):
    lock()
    return dict(include=[dict(family=family, shard=shard) for shard in range(max(SHARDS.values()))
                         for family in SHARDS if shard < SHARDS[family]])


def evaluate(identity):
    row = PANEL.case(*identity)
    validate(row, identity)
    return row


def generate(design, family, shard, output, engineering, workers):
    signature = lock()
    identities = tuple(roster(design, family, shard, engineering=engineering))
    output.mkdir(parents=True, exist_ok=True)
    path = output/f'{family}-{shard}.jsonl.gz'
    with ProcessPoolExecutor(max_workers=workers) as pool, compressed_records(path) as emit:
        for row in pool.map(evaluate, identities, chunksize=1):
            emit(row)
    write_json(path.with_suffix('.json'), dict(lock=signature, sha256=file_hash(path), rows=len(identities)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    operations = parser.add_subparsers(dest='operation', required=True)
    operations.add_parser('matrix')
    runner = operations.add_parser('generate')
    runner.add_argument('--family', choices=SHARDS, required=True)
    runner.add_argument('--shard', type=int, required=True)
    runner.add_argument('--output', type=Path, required=True)
    runner.add_argument('--engineering', action='store_true')
    runner.add_argument('--workers', type=int, default=2)
    family_report = operations.add_parser('family-report')
    family_report.add_argument('--family', choices=SHARDS, required=True)
    for command in (family_report, operations.add_parser('assemble')):
        command.add_argument('--source', type=Path, required=True)
        command.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    design = modules[__name__]
    if args.operation == 'matrix':
        print(json.dumps(matrix()))
    elif args.operation == 'generate':
        generate(design, args.family, args.shard, args.output, args.engineering, args.workers)
    elif args.operation == 'family-report':
        shared.family_report(design, args.family, args.source, args.output)
    else:
        with patch.multiple(checks, DRAWS=DRAWS, ARMS=ARMS, matrix=matrix, verdict=verdict):
            checks.assemble(design, args.source, args.output)


if __name__ == '__main__':
    main()
