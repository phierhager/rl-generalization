"""Seal the combined learner using only disclosed protected histories."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

from confirmatory.study import file_hash, read_json, write_json
from wide_transfer import coherent_window_transfer_external as preceding
from wide_transfer import pressure_memory_transfer_portfolio as comparison
from wide_transfer import verify_coherent_window_transfer as disclosed
from wide_transfer.verify import ROOT


BASE = 'pressure-memory-transfer'
LOCK = ROOT / f'wide_transfer/{BASE}-learner-lock.json'
REPLAYS = ROOT / f'wide_transfer/{BASE}-disclosed-replays.json'
PREVIOUS = 'wide_transfer/coherent-window-transfer-external-verification.json'
PREVIOUS_LOCK = '0dc89883caf558267fd86116d083650014fb9068a87c4ba36c13bb2416f2f60e'
learner = comparison.learner
NAMESPACE, DRAW = 'disclosed-pressure-and-repeated-sensing-readiness', 2235700
RECEIVER = learner.cadence.FAMILY
STORAGE, RANK, NATIVE = preceding.tasks.STORAGE, preceding.tasks.RANK, preceding.tasks.NATIVE
REFUSAL = preceding.REFUSAL
FAMILIES = disclosed.ALLOCATION, disclosed.INVESTMENT, disclosed.BEACON, RECEIVER, STORAGE, RANK, NATIVE
CASES = tuple((family, law, DRAW) for family in FAMILIES for law in preceding.regimes(STORAGE))
CASES += tuple((family, law, DRAW + 1) for family in (disclosed.BEACON, RECEIVER)
               for law in ('dynamics', 'objective', 'observation', 'actions'))
CASES += tuple((REFUSAL, law, DRAW) for law in preceding.regimes(REFUSAL))
SOURCES = (
    'WIDE_TRANSFER_PRESSURE_MEMORY_FREEZE.md', '.github/workflows/wide-transfer-pressure-memory-freeze.yml',
    'wide_transfer/checked_pressure_memory_service.py', 'wide_transfer/uncovered_route_pressure_service.py',
    'wide_transfer/checked_recurring_cadence_service.py', 'wide_transfer/recurring_window_cadence_development.py',
    'wide_transfer/recurring_cadence_early_rebind_development.py', 'wide_transfer/recurring_cadence_handoff_development.py',
    'wide_transfer/checked_signal_window_handoff_development.py', 'wide_transfer/pressure_memory_transfer_portfolio.py',
    'wide_transfer/pressure_memory_transfer_runner.py', 'wide_transfer/verify_pressure_memory_transfer.py',
    'wide_transfer/coherent-window-transfer-external-lock.json', 'wide_transfer/coherent-window-transfer-learner-lock.json',
    'wide_transfer/recurring-window-cadence-development.csv', 'wide_transfer/recurring-cadence-boundary-handoff-development.csv',
    'wide_transfer/uncovered-route-pressure-frequent-development.csv', PREVIOUS,
    f'wide_transfer/{BASE}-disclosed-replays.json',
)


def panel(family):
    if family in preceding.FAMILIES:
        return preceding
    if family == RECEIVER:
        return learner.cadence.design
    return disclosed.disclosed.panel(family)


def replay(identity):
    family, _, _ = identity
    result = learner.compare(panel(family), identity, namespace=NAMESPACE)
    arms = {}
    for arm, trace in result['arms'].items():
        if family == REFUSAL:
            if trace != dict(refused=True, spent=0):
                raise ValueError('an unsupported interface must refuse every allocation')
            arms[arm] = trace
            continue
        if trace['scope_failure'] or trace['paid_loss']:
            raise ValueError(f'scope or payment failed on {identity} for {arm}')
        approved = tuple((trial['route'], trial['start'], trial['finish']) for trial in trace['trials'] if trial['approval'])
        arms[arm] = dict(approved=approved, raw_loss=trace['any_raw_loss'], alarms=trace['alarms'],
                         gains={phase: score['gain'] for phase, score in trace['scores'].items()},
                         active_final=trace['scores']['final']['active'], monitor_handoff=trace['monitor_handoff'],
                         renewal_resets=len(trace['sequence_renewals']),
                         renewal_charge=sum(record[5] for record in trace['sequence_renewals']),
                         admitted_after_edit=tuple(route for route, start, _ in approved if start >= result['switch']))
    payload = json.dumps(result, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    return dict(identity=identity, sha256=sha256(payload).hexdigest(), arms=arms)


def check_readiness(rows):
    complete = {tuple(row['identity']): row['arms'][learner.PRIMARY] for row in rows}
    if len(complete) != len(CASES) or set(complete) != set(CASES):
        raise ValueError('replay every disclosed setting exactly once')
    for family in (disclosed.ALLOCATION, disclosed.INVESTMENT):
        if not any(any(route == learner.learner.coherent.TAG for route, *_ in record['approved'])
                   for (name, _, _), record in complete.items() if name == family):
            raise ValueError('exercise both previously checked coherent feedback routes')
    if not any(record['monitor_handoff']['cadence_handoff'] > 0 and learner.cadence.TAG in record['admitted_after_edit']
               for (family, _, _), record in complete.items() if family == RECEIVER):
        raise ValueError('exercise a recurring policy repair that uses operating evidence')
    if not any(record['monitor_handoff']['window_reassigned'] > 0 and
               learner.learner.window.TAG in record['admitted_after_edit']
               for (family, _, _), record in complete.items() if family == disclosed.BEACON):
        raise ValueError('exercise an observation-window repair that uses operating evidence')
    if not any(any(cause == 'command_pair_pressure_loss' for _, cause in record['alarms']) and
               not record['active_final'] for (family, law, _), record in complete.items()
               if family in (STORAGE, RANK) and law in ('aliased', 'misdirected')):
        raise ValueError('exercise the fallback pressure check and withdrawal on a disclosed controller')


def manifest():
    previous = preceding.lock()
    evidence = read_json(ROOT / PREVIOUS)
    if (previous != PREVIOUS_LOCK or evidence['registration'] != previous or evidence['shards'] != 240
            or evidence['matched_draws'] != 15360 or evidence['byte_exact'] != evidence['histories']):
        raise ValueError('authenticate the complete preceding registration before sealing its successor')
    return dict(baseline=previous, sources={name: file_hash(ROOT / name) for name in SOURCES})


def verify():
    if read_json(LOCK) != manifest():
        raise ValueError('the pressure and repair learner changed after sealing')
    return file_hash(LOCK)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument('--prepare-replays', type=Path)
    mode.add_argument('--output', type=Path)
    cli.add_argument('--workers', type=int, default=4)
    args = cli.parse_args()
    seal = verify() if args.output else None
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(replay, CASES))
    check_readiness(rows)
    destination = args.output or args.prepare_replays
    destination.parent.mkdir(parents=True, exist_ok=True)
    if args.prepare_replays:
        write_json(destination, rows)
    elif json.loads(json.dumps(rows)) == read_json(REPLAYS):
        write_json(destination, dict(learner=seal, replays=rows))
    else:
        raise ValueError('the hosted learner does not match its disclosed replay freeze')


if __name__ == '__main__':
    main()
