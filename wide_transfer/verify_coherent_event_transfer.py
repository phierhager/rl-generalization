"""Authenticate coherent-event learning on disclosed histories before choosing new domains."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

from confirmatory.study import file_hash, read_json, write_json
from wide_transfer import coherent_event_transfer_portfolio as learner
from wide_transfer import event_feedback_composition_development as development
from wide_transfer import variable_history_native_companion as companion
from wide_transfer.envelope_panel import Family
from wide_transfer.verify import ROOT


BASE = 'coherent-event-transfer'
LOCK = ROOT / f'wide_transfer/{BASE}-learner-lock.json'
REPLAYS = ROOT / f'wide_transfer/{BASE}-disclosed-replays.json'
PRECEDING_VERIFICATION = 'wide_transfer/variable-history-native-companion-verification.json'
NAMESPACE, DRAW = 'disclosed-coherent-feedback-readiness', 2232200
EXTERNAL = development.external
CASES = tuple((family, law, DRAW) for family in (development.ALLOCATION, development.INVESTMENT)
              for law in EXTERNAL.regimes(development.ALLOCATION))
CASES += tuple((EXTERNAL.tasks.MEMBRANE, law, DRAW) for law in ('stationary', 'dynamics', 'observation'))
CASES += tuple((EXTERNAL.tasks.TELEMETRY, law, DRAW) for law in ('stationary', 'observation'))
CASES += tuple((companion.tasks.NATIVE, law, DRAW) for law in ('stationary', 'objective', 'actions'))
CASES += tuple((companion.REFUSAL, law, DRAW) for law in companion.regimes(companion.REFUSAL))
SOURCES = (
    'WIDE_TRANSFER_COHERENT_EVENT_FREEZE.md',
    '.github/workflows/wide-transfer-coherent-event-freeze.yml',
    'WIDE_TRANSFER_COHERENT_EVENT_COMPOSITION_DEVELOPMENT.md',
    'wide_transfer/action_specific_event_development.py',
    'wide_transfer/event_feedback_composition_development.py',
    'wide_transfer/coherent_event_composition_development.py',
    'wide_transfer/checked_coherent_event_service.py',
    'wide_transfer/coherent-event-composition-extended.csv',
    'wide_transfer/coherent-event-live-development.csv',
    'wide_transfer/coherent_event_transfer_portfolio.py',
    'wide_transfer/coherent_event_transfer_runner.py',
    'wide_transfer/verify_coherent_event_transfer.py',
    'wide_transfer/variable-history-native-companion-lock.json', PRECEDING_VERIFICATION,
    f'wide_transfer/{BASE}-disclosed-replays.json',
)


def panel(family):
    if family in companion.FAMILIES:
        return companion
    if family != development.INVESTMENT:
        return EXTERNAL
    event = development.event
    specification = {name: Family(task.horizon, task.baseline, True) for name, task in event.JITTERED.items()}
    return SimpleNamespace(**vars(event.panel(True)), FAMILIES=specification, REFUSAL='unprotected')


def replay(identity):
    design = panel(identity[0])
    result = learner.compare(design, identity, namespace=NAMESPACE)
    record = {}
    for arm, outcome in result['arms'].items():
        if identity[0] == design.REFUSAL:
            if outcome != dict(refused=True, spent=0):
                raise ValueError('the disclosed unsupported interface tried to act')
            record[arm] = outcome
            continue
        if outcome['scope_failure'] or outcome['paid_loss']:
            raise ValueError(f'scope or payment failure in {identity}/{arm}')
        releases = [trial for trial in outcome['trials'] if trial['approval']]
        record[arm] = dict(alarms=outcome['alarms'], raw_loss=outcome['any_raw_loss'],
                           gains={phase: score['gain'] for phase, score in outcome['scores'].items()},
                           approved=[(trial['route'], trial['start'], trial['fit_charge'], trial['audit_charge'])
                                     for trial in releases],
                           coherent_repair=any(trial['route'] == learner.learner.TAG
                                               and trial['start'] >= result['switch'] for trial in releases))
    payload = json.dumps(result, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    return dict(identity=identity, sha256=sha256(payload).hexdigest(), arms=record)


def manifest():
    previous = companion.lock()
    evidence = read_json(ROOT / PRECEDING_VERIFICATION)
    if (evidence['registration'] != previous or evidence['shards'] != 72 or evidence['byte_exact'] != 27):
        raise ValueError('verify the native companion before freezing its successor')
    return dict(previous=previous, files={name: file_hash(ROOT / name) for name in SOURCES})


def verify():
    if read_json(LOCK) != manifest():
        raise ValueError('the learner or its tests changed after the freeze')
    return file_hash(LOCK)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group(required=True)
    options.add_argument('--prepare-replays', type=Path)
    options.add_argument('--output', type=Path)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    seal = verify() if args.output else None
    with ProcessPoolExecutor(max_workers=args.workers) as workers:
        rows = list(workers.map(replay, CASES))
    coherent_uses = {row['identity'][0] for row in rows if any(tag == learner.learner.TAG
                     for tag, *_ in row['arms'][learner.PRIMARY].get('approved', ()))}
    if not {development.ALLOCATION, development.INVESTMENT} <= coherent_uses or not any(
            row['arms'][learner.PRIMARY].get('coherent_repair') for row in rows):
        raise ValueError('readiness must exercise coherent admission and live repair')
    target = args.prepare_replays or args.output
    target.parent.mkdir(parents=True, exist_ok=True)
    if args.prepare_replays:
        write_json(target, rows)
    elif json.loads(json.dumps(rows)) == read_json(REPLAYS):
        write_json(target, dict(learner=seal, replays=rows))
    else:
        raise ValueError('hosted readiness differs from the disclosed histories')


if __name__ == '__main__':
    main()
