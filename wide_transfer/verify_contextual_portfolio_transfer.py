"""Seal the combined proposal routes before first-assessment family selection."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

from confirmatory.study import file_hash, read_json, write_json
from wide_transfer import commitment_slot_transfer_external as preceding
from wide_transfer import contextual_portfolio_transfer_runner as study
from wide_transfer import complete_and_contextual_portfolio as live
from wide_transfer.verify import ROOT


BASE = 'contextual-portfolio-transfer'
LOCK = ROOT / f'wide_transfer/{BASE}-learner-lock.json'
REPLAYS = ROOT / f'wide_transfer/{BASE}-disclosed-replays.json'
PRECEDING = ROOT / 'wide_transfer/commitment-slot-transfer-external-verification.json'
DRAW = 2253400
ORDINARY_AND_ADVERSE = (*live.slot.latest.NOMINATIONS, *live.slot.preceding.NOMINATIONS,
                        live.contextual.reply.patterns.CHANNEL, preceding.tasks.BRACING, preceding.tasks.CENSORED)
CASES = tuple((family, law, DRAW) for family in (*ORDINARY_AND_ADVERSE, live.slot.latest.REFUSAL)
              for law in live.PANELS[family].regimes(family))
SPARSE = set(live.slot.latest.NOMINATIONS) - {live.slot.latest.tasks.REPORTS}
SOURCES = (
    'WIDE_TRANSFER_CONTEXTUAL_PORTFOLIO_FREEZE.md', '.github/workflows/wide-transfer-contextual-portfolio-freeze.yml',
    'wide_transfer/verify_contextual_portfolio_transfer.py', 'wide_transfer/contextual_portfolio_transfer_runner.py',
    'wide_transfer/complete_and_contextual_portfolio.py', 'wide_transfer/separated_contextual_replies_service.py',
    'wide_transfer/separated_contextual_replies_development.py', 'wide_transfer/calibrated_parity_binding_development.py',
    'wide_transfer/calibrated_parity_archive_development.py', 'wide_transfer/quick_contextual_reply_repair_development.py',
    'wide_transfer/paired_event_program_development.py', 'wide_transfer/paired_event_program_service.py',
    PRECEDING.relative_to(ROOT).as_posix(), REPLAYS.relative_to(ROOT).as_posix(),
)


def reproduce(identity):
    return study.compare(live.PANELS[identity[0]], identity, namespace='disclosed-contextual-portfolio-readiness')


def readiness(rows):
    roster = {(row['family'], row['law'], row['draw']) for row in rows}
    if roster != set(CASES) or len(rows) != len(CASES):
        raise ValueError('reproduce every readiness case exactly once')
    if any(set(row['arms']) != set(study.ARMS) for row in rows):
        raise ValueError('include every comparison arm')
    protected = [row for row in rows if row['family'] != live.slot.latest.REFUSAL]
    for row in rows:
        if row['family'] == live.slot.latest.REFUSAL:
            if any(not trace.get('refused') or trace['spent'] for trace in row['arms'].values()):
                raise ValueError('missing protection must decline before any interaction')
        elif any(trace['paid_loss'] or trace['scope_failure'] for trace in row['arms'].values()):
            raise ValueError('preserve the protected scope on the disclosed roster')

    for row in protected:
        if row['family'] in SPARSE:
            for arm in (study.PRIMARY, study.ARCHIVE):
                reference, candidate = (dict(row['arms'][name]) for name in (study.REFERENCE, arm))
                reference.pop('separated_contextual_replies')
                used = candidate.pop('separated_contextual_replies')
                reference.pop('paired_event_programs')
                paired = candidate.pop('paired_event_programs')
                if any(used.values()) or any(paired.values()) or reference != candidate:
                    raise ValueError('preserve complete programs when contextual support is absent')
    for arm in (study.PRIMARY, study.ARCHIVE):
        if not any(t['approval'] and t['route'] == live.contextual.TAG
                   for row in protected for t in row['arms'][arm]['trials']):
            raise ValueError('exercise the contextual route through independent admission')
        if not any(t['approval'] and t['route'] == live.events.TAG
                   for row in protected for t in row['arms'][arm]['trials']):
            raise ValueError('exercise variable-time event programs through independent admission')
    if not any(row['arms'][study.ARCHIVE]['separated_contextual_replies'].get('rebound_nominations') for row in protected):
        raise ValueError('exercise an archive rebinding on the preparation roster')


def manifest():
    report = read_json(PRECEDING)
    lock = preceding.lock()
    if (report['registration'] != lock or report['shards'] != 240 or report['matched_draws'] != 15360
            or report['byte_exact'] != report['histories']):
        raise ValueError('verify the preceding external report and replay histories before a new seal')
    return dict(preceding=lock, sources={name: file_hash(ROOT / name) for name in SOURCES})


def verify():
    if read_json(LOCK) != manifest():
        raise ValueError('the combined proposal portfolio or its evidence changed')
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
                raise ValueError('the hosted preparation differs from the sealed histories')
            args.output.parent.mkdir(parents=True, exist_ok=True)
            write_json(args.output, dict(learner=lock, replays=rows))
