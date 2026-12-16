"""Seal the memory and coherent feedback learner on disclosed protected histories."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

from confirmatory.study import file_hash, read_json, write_json
from wide_transfer import coherent_event_transfer_external as preceding
from wide_transfer import coherent_window_transfer_portfolio as learner
from wide_transfer import verify_coherent_event_transfer as disclosed
from wide_transfer.verify import ROOT


BASE = 'coherent-window-transfer'
LOCK = ROOT / f'wide_transfer/{BASE}-learner-lock.json'
REPLAYS = ROOT / f'wide_transfer/{BASE}-disclosed-replays.json'
PREVIOUS = 'wide_transfer/coherent-event-transfer-external-verification.json'
PREVIOUS_LOCK = '020d8c11113a7bafdd0f706a9ee3fd127dfac9dc059bec72dbe495830ae48400'
NAMESPACE, DRAW = 'disclosed-timing-checked-memory-readiness', 2232920
WINDOW, SIGNAL = learner.learner.window, learner.learner.window.signal.FAMILY
ALLOCATION, INVESTMENT = disclosed.development.ALLOCATION, disclosed.development.INVESTMENT
BEACON, NATIVE = disclosed.EXTERNAL.tasks.TELEMETRY, disclosed.companion.tasks.NATIVE
XIANGQI = preceding.tasks.XIANGQI
CASES = tuple((family, law, DRAW) for family in (ALLOCATION, INVESTMENT, SIGNAL, BEACON)
              for law in WINDOW.windows.design.regimes(SIGNAL))
CASES += ((BEACON, 'dynamics', DRAW + 1), (BEACON, 'observation', DRAW + 1), (NATIVE, 'objective', DRAW))
CASES += tuple((XIANGQI, law, 2233620) for law in ('stationary', 'objective', 'observation'))
CASES += tuple((disclosed.companion.REFUSAL, law, DRAW) for law in disclosed.companion.regimes(disclosed.companion.REFUSAL))
SOURCES = (
    'WIDE_TRANSFER_COHERENT_WINDOW_FREEZE.md', 'WIDE_TRANSFER_CHECKED_SIGNAL_WINDOWS_DEVELOPMENT.md',
    'WIDE_TRANSFER_CHECKED_COHERENT_WINDOW_DEVELOPMENT.md', '.github/workflows/wide-transfer-coherent-window-freeze.yml',
    'wide_transfer/checked_coherent_window_service.py', 'wide_transfer/checked_signal_window_timing_service.py',
    'wide_transfer/checked_signal_window_rebinding_service.py', 'wide_transfer/checked_signal_window_service.py',
    'wide_transfer/checked_signal_windows_development.py', 'wide_transfer/validated_memory_window_development.py',
    'WIDE_TRANSFER_COHERENT_OPPORTUNITY_DEVELOPMENT.md', 'wide_transfer/checked_coherent_opportunity_service.py',
    'wide_transfer/coherent_window_transfer_portfolio.py', 'wide_transfer/coherent_window_transfer_runner.py',
    'wide_transfer/verify_coherent_window_transfer.py', 'wide_transfer/coherent-event-transfer-external-lock.json',
    'wide_transfer/checked-coherent-window-timing-development.csv', 'wide_transfer/coherent-opportunity-development.csv',
    PREVIOUS, f'wide_transfer/{BASE}-disclosed-replays.json',
)


def replay(identity):
    panels = {SIGNAL: WINDOW.windows.design, XIANGQI: preceding}
    design = panels.get(identity[0]) or disclosed.panel(identity[0])
    result = learner.compare(design, identity, namespace=NAMESPACE)
    arms = {}
    for arm, outcome in result['arms'].items():
        if identity[0] == design.REFUSAL:
            if outcome != dict(refused=True, spent=0):
                raise ValueError('an unsupported interface must refuse every allocation')
            arms[arm] = outcome
            continue
        if outcome['scope_failure'] or outcome['paid_loss']:
            raise ValueError(f'scope or payment failed on {identity} for {arm}')
        approved = tuple((trial['route'], trial['start'], trial['finish']) for trial in outcome['trials'] if trial['approval'])
        arms[arm] = dict(approved=approved, raw_loss=outcome['any_raw_loss'], alarms=outcome['alarms'],
                         gains={phase: score['gain'] for phase, score in outcome['scores'].items()},
                         literal_fallback=sum(trial['literal_opportunity_resets'] for trial in outcome['trials']),
                         window_repair=any(route == WINDOW.TAG and start >= result['switch']
                                           for route, start, _ in approved))
    payload = json.dumps(result, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    return dict(identity=identity, sha256=sha256(payload).hexdigest(), arms=arms)


def check_readiness(rows):
    routes = defaultdict(set)
    for row in rows:
        routes[row['identity'][0]].update(tag for tag, *_ in row['arms'][learner.PRIMARY].get('approved', ()))
    if any(learner.learner.coherent.TAG not in routes[family] for family in (ALLOCATION, INVESTMENT)):
        raise ValueError('readiness must exercise both disclosed coherent feedback mechanisms')
    if not any(row['identity'][0] == BEACON and row['arms'][learner.PRIMARY]['window_repair'] for row in rows):
        raise ValueError('readiness must exercise a checked window after a live edit')
    xiangqi = [row['arms'] for row in rows if row['identity'][0] == XIANGQI]
    if not xiangqi or not all(arms[learner.PRIMARY]['literal_fallback'] > 0 and
                              arms[learner.PRIMARY]['gains'] == arms[learner.REFERENCE]['gains'] for arms in xiangqi):
        raise ValueError('readiness must preserve available literal gain in the disclosed empty-context cases')


def manifest():
    baseline = disclosed.verify()
    evidence = read_json(ROOT / PREVIOUS)
    if (evidence['registration'] != PREVIOUS_LOCK or evidence['shards'] != 240 or evidence['matched_draws'] != 15360
            or evidence['byte_exact'] != evidence['histories']):
        raise ValueError('authenticate the complete preceding registration before sealing its successor')
    return dict(baseline=baseline, sources={name: file_hash(ROOT / name) for name in SOURCES})


def verify():
    if read_json(LOCK) != manifest():
        raise ValueError('the checked memory learner or its evidence changed after freezing')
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
