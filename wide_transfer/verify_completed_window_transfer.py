"""Freeze the complete-window portfolio after the preceding external evidence is verified."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

from confirmatory.study import file_hash, read_json, write_json
from wide_transfer import completed_window_transfer_runner as study
from wide_transfer import contextual_portfolio_transfer_external as previous
from wide_transfer import verify_contextual_portfolio_transfer as earlier
from wide_transfer.verify import ROOT


BASE = 'completed-window-transfer'
LOCK = ROOT / f'wide_transfer/{BASE}-learner-lock.json'
REPLAYS = ROOT / f'wide_transfer/{BASE}-disclosed-replays.json'
PRECEDING = ROOT / 'wide_transfer/contextual-portfolio-transfer-external-verification.json'
DRAW = 2255600
PANELS = {**study.live.PANELS, **dict.fromkeys(previous.NOMINATIONS, previous)}
TARGETS = (*earlier.ORDINARY_AND_ADVERSE, *previous.NOMINATIONS, study.live.timing.reader.disclosed.REFUSAL)
CASES = tuple((family, law, DRAW) for family in TARGETS for law in PANELS[family].regimes(family))
SPARSE = {
    study.live.timing.reader.disclosed.tasks.NATIVE,
    study.live.timing.reader.disclosed.tasks.CRAWLER,
    study.live.timing.reader.disclosed.tasks.BRACING,
}
SOURCES = (
    'WIDE_TRANSFER_COMPLETED_WINDOW_TRANSFER_FREEZE.md', '.github/workflows/wide-transfer-completed-window-transfer-freeze.yml',
    'wide_transfer/verify_completed_window_transfer.py', 'wide_transfer/completed_window_transfer_runner.py',
    'wide_transfer/censored_portfolio_development.py', 'wide_transfer/censored_reply_service_development.py',
    'wide_transfer/censored_reply_binding_development.py', 'wide_transfer/censored_reply_archive_development.py',
    PRECEDING.relative_to(ROOT).as_posix(), REPLAYS.relative_to(ROOT).as_posix(),
)


def reproduce(identity):
    return study.compare(PANELS[identity[0]], identity, namespace='disclosed-completed-window-readiness')


def readiness(rows):
    if len(rows) != len(CASES) or {(row['family'], row['law'], row['draw']) for row in rows} != set(CASES):
        raise ValueError('cover every disclosed preparation case exactly once')
    if any(set(row['arms']) != set(study.ARMS) for row in rows):
        raise ValueError('cover every comparison arm')
    exercised = dict(fresh=False, rebound=False, event=False, contextual=False)
    for row in rows:
        family = row['family']
        histories = row['arms']
        if family == study.live.timing.reader.disclosed.REFUSAL:
            if any(trace != dict(refused=True, spent=0) for trace in histories.values()):
                raise ValueError('missing protection requires immediate refusal')
            continue
        if any(trace['paid_loss'] or trace['scope_failure'] for trace in histories.values()):
            raise ValueError('verify the protected scope before first assessment')
        for arm in (study.FRESH, study.PRIMARY):
            trace = histories[arm]
            if family in SPARSE:
                control = dict(histories[study.REFERENCE])
                candidate = dict(trace)
                control.pop('completed_window_replies')
                counts = candidate.pop('completed_window_replies')
                if control != candidate or any(counts.values()):
                    raise ValueError('preserve the existing portfolio when windows supply no new evidence')
            admitted = {attempt['route'] for attempt in trace['trials'] if attempt['approval']}
            exercised['fresh'] |= arm == study.FRESH and study.live.timing.TAG in admitted
            exercised['rebound'] |= bool(arm == study.PRIMARY and study.live.timing.TAG in admitted and
                                         trace['completed_window_replies']['rebound'])
            exercised['event'] |= study.live.timing.portfolio.events.TAG in admitted
            exercised['contextual'] |= study.live.timing.portfolio.contextual.TAG in admitted
    if not all(exercised.values()):
        raise ValueError(f'exercise every proposal and repair route before selection: {exercised}')


def manifest():
    report = read_json(PRECEDING)
    lock = previous.lock()
    if (report['registration'] != lock or report['shards'] != 240 or report['matched_draws'] != 15360
            or report['byte_exact'] != report['histories'] or report['histories'] < 90):
        raise ValueError('close and independently reproduce the preceding study before registering another')
    return dict(preceding=lock, sources={name: file_hash(ROOT / name) for name in SOURCES})


def verify():
    if read_json(LOCK) != manifest():
        raise ValueError('the completed observation window portfolio changed after the seal')
    return file_hash(LOCK)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    command = cli.add_mutually_exclusive_group(required=True)
    command.add_argument('--prepare-replays', action='store_true')
    command.add_argument('--seal', action='store_true')
    command.add_argument('--output', type=Path)
    cli.add_argument('--workers', type=int, default=4)
    args = cli.parse_args()
    if args.seal:
        readiness(read_json(REPLAYS))
        write_json(LOCK, manifest())
    else:
        lock = verify() if args.output else None
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            rows = list(pool.map(reproduce, CASES))
        readiness(rows)
        if args.prepare_replays:
            write_json(REPLAYS, rows)
        else:
            if json.loads(json.dumps(rows)) != read_json(REPLAYS):
                raise ValueError('the hosted repetitions must match the sealed disclosed histories')
            args.output.parent.mkdir(parents=True, exist_ok=True)
            write_json(args.output, dict(learner=lock, replays=rows))
