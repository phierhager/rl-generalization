"""Seal contextual delay admission and its candidate comparisons before task selection."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

from confirmatory.study import file_hash, read_json, write_json
from wide_transfer import contextual_delay_model_development as development
from wide_transfer import contextual_delay_transfer_runner as study
from wide_transfer import protected_excitation_external as previous
from wide_transfer.panel import REGIMES
from wide_transfer.verify import ROOT


BASE = 'contextual-delay-transfer'
LOCK = ROOT / f'wide_transfer/{BASE}-learner-lock.json'
REPLAYS = ROOT / f'wide_transfer/{BASE}-disclosed-replays.json'
PREVIOUS = ROOT / 'wide_transfer/protected-excitation-external-verification.json'
BASE_CASES = tuple(('disclosed', family, law, draw) for family in previous.FAMILIES
                   for law in previous.regimes(family) for draw in (2267500, 2267501))
CONTROL_CASES = tuple((cohort, development.FAMILY, law, draw) for cohort in development.TYPES
                      for law in (*REGIMES, 'aliased', 'misdirected') for draw in (2267500, 2267501))
CASES = (*BASE_CASES, *CONTROL_CASES)
SOURCES = (
    'WIDE_TRANSFER_CONTEXTUAL_DELAY_FREEZE.md',
    '.github/workflows/wide-transfer-contextual-delay-transfer-freeze.yml',
    'wide_transfer/contextual_delay_transfer_runner.py',
    'wide_transfer/verify_contextual_delay_transfer.py',
    'wide_transfer/contextual_delay_model_development.py',
    'wide_transfer/contextual_delay_live_development.py',
    PREVIOUS.relative_to(ROOT).as_posix(),
    REPLAYS.relative_to(ROOT).as_posix(),
)


def reproduce(case):
    cohort, family, law, draw = case
    design = previous if cohort == 'disclosed' else development.make_design(cohort)
    result = study.compare(design, (family, law, draw), f'disclosed-context-delay-readiness:{cohort}')
    return dict(result, cohort=cohort)


def readiness(rows):
    identities = {(row['cohort'], row['family'], row['law'], row['draw']) for row in rows}
    if identities != set(CASES) or len(rows) != len(CASES):
        raise ValueError('cover every disclosed readiness case exactly once')
    supported = {'disclosed_latch': False, 'public_context': False}
    for row in rows:
        arms = row['arms']
        if set(arms) != set(study.ARMS):
            raise ValueError('exercise every frozen alternative')
        if row['family'] == previous.REFUSAL:
            if any(trace != dict(refused=True, spent=0) for trace in arms.values()):
                raise ValueError('decline the two inadequate-protection controls before sampling')
            continue
        if any(trace['paid_loss'] or trace['scope_failure'] for trace in arms.values()):
            raise ValueError('verify paid protection in every diagnostic and method')
        nominated = arms[study.PRIMARY]['contextual_delay'].get('context_nominations', 0)
        if row['cohort'] in ('fixed_delay', 'hidden_delay') and nominated:
            raise ValueError('the disclosed constant and independently hidden delays must decline added context structure')
        if row['family'] == previous.tasks.LATCH and row['law'] == 'observation':
            supported['disclosed_latch'] |= bool(nominated)
        if row['cohort'] == 'public_context' and row['law'] in REGIMES:
            supported['public_context'] |= bool(nominated)
    if not all(supported.values()):
        raise ValueError('verify contextual proposals on both disclosed mechanisms with a public cue')


def manifest():
    preceding = read_json(PREVIOUS)
    previous_lock = previous.lock()
    if (preceding['registration'] != previous_lock or preceding['shards'] != 240
            or preceding['matched_draws'] != 15360 or preceding['histories'] != preceding['byte_exact']
            or preceding['histories'] < 90):
        raise ValueError('authenticate the previous registered report and replay history before this seal')
    return dict(preceding=previous_lock, sources={name: file_hash(ROOT / name) for name in SOURCES})


def verify():
    if read_json(LOCK) != manifest():
        raise ValueError('the contextual delay learner or prospective protocol changed after the seal')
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
                raise ValueError('hosted histories differ from the disclosed readiness roster')
            args.output.parent.mkdir(parents=True, exist_ok=True)
            write_json(args.output, dict(learner=lock, replays=rows))
