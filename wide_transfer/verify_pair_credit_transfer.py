"""Seal the composed learner before selecting any new environment families."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

from confirmatory.study import file_hash, read_json, write_json
from wide_transfer import adaptive_evidence_transfer_external as disclosed
from wide_transfer import pair_credit_transfer_runner as study
from wide_transfer import paired_event_return_study as precedent
from wide_transfer.verify import ROOT


BASE = 'pair-credit-transfer'
LOCK = ROOT / f'wide_transfer/{BASE}-learner-lock.json'
PILOT = 'wide_transfer/paired-event-live-development.csv'
PILOT_SHA = '7cf546a5068fb254d2072d422c0ef4935c289de8ac3c480fec46f0ec60b0a468'
PRIOR = 'wide_transfer/paired-event-return-verification.json'
SOURCES = ('WIDE_TRANSFER_PAIR_CREDIT_TRANSFER_FREEZE.md', f'.github/workflows/wide-transfer-{BASE}-freeze.yml',
           'wide_transfer/pair_credit_transfer_runner.py', 'wide_transfer/verify_pair_credit_transfer.py',
           'wide_transfer/paired_event_live_development.py', 'wide_transfer/history_refinement_live_development.py',
           'wide_transfer/protected_history_policy_refinement.py', 'wide_transfer/history_return_live_development.py',
           'wide_transfer/evidence_selected_control.py', 'wide_transfer/reset_receipt_development.py',
           'wide_transfer/matched_pressure_witness_boundary.py', 'wide_transfer/observed_dynamics_service.py',
           'wide_transfer/public_cue_transfer_evaluation.py', PILOT, PRIOR)
EXTENSION_CASE = 'continuous_masked_inventory_hedge', 'observation', 2282000
CASES = (*((family, law, 2284499) for family in disclosed.FAMILIES for law in disclosed.regimes(family)),
         EXTENSION_CASE)


def predecessor():
    lock = precedent.lock()
    receipt = read_json(ROOT / PRIOR)
    if (receipt['registration'] != lock or receipt['shards'] != 80 or receipt['matched_draws'] != 10240
            or receipt['histories'] != receipt['byte_exact'] or receipt['report'] != 16962184578
            or file_hash(ROOT / PILOT) != PILOT_SHA):
        raise ValueError('authenticate the registered pair evidence and its independently reproduced live pilot')
    return dict(registration=lock, report=receipt['report'], report_sha256=receipt['report_sha256'], pilot=PILOT_SHA)


def manifest():
    return dict(preceding=predecessor(), sources={path: file_hash(ROOT / path) for path in SOURCES})


def verify():
    if read_json(LOCK) != manifest():
        raise ValueError('the learner or its preselection evaluation changed')
    return file_hash(LOCK)


def reproduce(identity):
    namespace = disclosed.study.NAMESPACE if identity == EXTENSION_CASE else study.paired.NAMESPACE
    row = study.compare(disclosed, identity, namespace)
    data = (json.dumps(row, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n').encode()
    family, law, draw = identity
    trace = row['arms'][study.CONTROL]
    result = dict(family=family, law=law, draw=draw, sha256=sha256(data).hexdigest())
    if family == disclosed.REFUSAL:
        if any(arm != dict(refused=True, spent=0) for arm in row['arms'].values()):
            raise ValueError('the refusal controls must incur zero spend')
        return dict(result, refused=True)
    if any(arm['scope_failure'] or arm['paid_loss'] for arm in row['arms'].values()):
        raise ValueError('the preselection replay exceeded its protected scope')
    if identity == EXTENSION_CASE:
        control = {key: value for key, value in trace.items() if key != 'paired_nomination'}
        if any({key: value for key, value in arm.items() if key != 'paired_nomination'} != control
               for arm in row['arms'].values()):
            raise ValueError('both joint branches must preserve the existing compact continuation')
    return dict(result, refused=False, extensions=sum(fit['stage'] == 'extension_screen_passed'
                                                      for fit in trace['history_return']),
                approvals={arm: len(study.pair_trials(row['arms'][arm])) for arm in (study.ADDITIVE, study.JOINT)})


def authenticate_rows(rows):
    if len(rows) != len(CASES) or {(row['family'], row['law'], row['draw']) for row in rows} != set(CASES):
        raise ValueError('require the complete disclosed engineering roster')
    if sum(row['refused'] for row in rows) != 2 or not any(row.get('extensions') for row in rows):
        raise ValueError('exercise both refusals and the compact continuation')
    for arm in (study.ADDITIVE, study.JOINT):
        if not any(row.get('approvals', {}).get(arm) for row in rows):
            raise ValueError('exercise live admission for both factorial fits')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    operation = parser.add_mutually_exclusive_group(required=True)
    operation.add_argument('--seal', action='store_true')
    operation.add_argument('--output', type=Path)
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    if args.seal:
        write_json(LOCK, manifest())
        return
    learner = verify()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(reproduce, CASES))
    authenticate_rows(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, dict(learner=learner, preceding=predecessor(), replays=rows))


if __name__ == '__main__':
    main()
