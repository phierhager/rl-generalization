"""Seal the probe priority and compact reply learner on disclosed histories."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

from confirmatory.study import file_hash, read_json, write_json
from wide_transfer import evidence_priority_transfer_portfolio as portfolio
from wide_transfer import program_return_screen_study as disclosed
from wide_transfer.verify import ROOT


BASE = 'evidence-priority-transfer'
LOCK = ROOT / f'wide_transfer/{BASE}-learner-lock.json'
REPLAYS = ROOT / f'wide_transfer/{BASE}-disclosed-replays.json'
PREVIOUS = ROOT / 'wide_transfer/program-return-screen-development-verification.json'
NAMESPACE, DRAW = 'disclosed-evidence-priority-readiness', 2243900
CONDITIONS = tuple((family, law) for family in disclosed.FAMILIES for law in disclosed.regimes(family))
CASES = tuple((family, law, DRAW) for family, law in CONDITIONS)
CASES += tuple((family, law, DRAW+1) for family, law in ((disclosed.CHANNEL, 'observation'),
                                                        (disclosed.GROUP, 'objective'),
                                                        (disclosed.AUTOFOCUS, 'dynamics'),
                                                        (disclosed.MELODY, 'actions')))
SOURCES = (
    'WIDE_TRANSFER_EVIDENCE_PRIORITY_FREEZE.md',
    '.github/workflows/wide-transfer-evidence-priority-freeze.yml',
    'wide_transfer/evidence_priority_transfer_portfolio.py',
    'wide_transfer/evidence_priority_transfer_runner.py',
    'wide_transfer/verify_evidence_priority_transfer.py',
    'wide_transfer/prefix_program_priority_development.py',
    'wide_transfer/ordered_program_discovery_development.py',
    'wide_transfer/adaptive_reply_refresh_development.py',
    'wide_transfer/compact_reply_refresh_development.py',
    'wide_transfer/sequential_reply_recheck_development.py',
    'wide_transfer/adaptive-reply-refresh-development.csv',
    'wide_transfer/prefix-program-priority-development.csv',
    'wide_transfer/program-return-screen-development-lock.json',
    str(PREVIOUS.relative_to(ROOT)), str(REPLAYS.relative_to(ROOT)),
)


def replay(identity):
    case = portfolio.compare(disclosed, identity, namespace=NAMESPACE)
    checked = {}
    for arm, outcome in case['arms'].items():
        if identity[0] == disclosed.REFUSAL:
            if outcome != dict(refused=True, spent=0):
                raise ValueError('missing protection must refuse before taking any action')
            checked[arm] = outcome
            continue
        if outcome['paid_loss'] or outcome['scope_failure']:
            raise ValueError(f'{identity} {arm} violated the protected scope')
        checked[arm] = dict(gain={phase: score['gain'] for phase, score in outcome['scores'].items()},
                            raw_loss=outcome['any_raw_loss'],
                            accepted=[(trial['route'], trial['start'], trial['finish']) for trial in outcome['trials']
                                      if trial['approval']],
                            programs=outcome['program_return_screen'], repair=outcome['adaptive_reply_refresh'])
    payload = json.dumps(case, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    return dict(identity=identity, sha256=sha256(payload).hexdigest(), arms=checked)


def check_readiness(rows):
    identities = {tuple(row['identity']) for row in rows}
    if len(rows) != len(CASES) or identities != set(CASES):
        raise ValueError('replay the exact disclosed cases before selecting new environments')
    candidates = [row['arms'][portfolio.PRIMARY] for row in rows if row['identity'][0] != disclosed.REFUSAL]
    if not any(result['programs']['proposals'] for result in candidates):
        raise ValueError('exercise a program proposal before sealing this portfolio')
    if not any(result['repair']['first_survey_supported'] and result['gain']['final'] >= .80 for result in candidates):
        raise ValueError('exercise a compact structural refit before sealing this portfolio')


def manifest():
    preceding = disclosed.lock()
    evidence = read_json(PREVIOUS)
    if (evidence['registration'] != preceding or evidence['shards'] != 152 or evidence['matched_draws'] != 9728
            or evidence['byte_exact'] != evidence['histories']):
        raise ValueError('require the completed and independently reproduced program-screen study')
    return dict(preceding=preceding, sources={path: file_hash(ROOT/path) for path in SOURCES})


def verify():
    if read_json(LOCK) != manifest():
        raise ValueError('the frozen program priority, sensing rule or evaluation source changed')
    return file_hash(LOCK)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    command = parser.add_mutually_exclusive_group(required=True)
    command.add_argument('--prepare-replays', type=Path)
    command.add_argument('--output', type=Path)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    seal = verify() if args.output else None
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        measured = list(pool.map(replay, CASES))
    check_readiness(measured)
    destination = args.prepare_replays or args.output
    destination.parent.mkdir(parents=True, exist_ok=True)
    if args.prepare_replays:
        write_json(destination, measured)
    elif json.loads(json.dumps(measured)) == read_json(REPLAYS):
        write_json(destination, dict(learner=seal, replays=measured))
    else:
        raise ValueError('the hosted disclosed replays differ from the preselection seal')
