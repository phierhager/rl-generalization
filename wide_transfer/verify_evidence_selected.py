"""Verify the learner, scorer and disclosed histories before selecting new families."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

from confirmatory.study import file_hash, read_json, write_json
from wide_transfer import calendar_relabeling_study as relocation
from wide_transfer import conditional_report_repair_study as readout
from wide_transfer import evidence_selected_qualification as study
from wide_transfer import history_feedback_study as continuous
from wide_transfer.envelope_panel import Family, OUTSIDE
from wide_transfer.verify import ROOT


LOCK = ROOT / 'wide_transfer/evidence-selected-learner-lock.json'
REPLAYS = ROOT / 'wide_transfer/evidence-selected-disclosed-replays.json'
SOURCES = (
    'WIDE_TRANSFER_EVIDENCE_SELECTED_FREEZE.md', '.github/workflows/wide-transfer-evidence-selected-freeze.yml',
    '.github/workflows/wide-transfer-evidence-selected-qualification.yml',
    'wide_transfer/evidence_selected_control.py', 'wide_transfer/evidence_selected_service.py',
    'wide_transfer/evidence_selected_qualification.py', 'wide_transfer/verify_evidence_selected.py',
    'wide_transfer/evidence-selected-disclosed-replays.json',
    'wide_transfer/paired_gain_watch.py', 'wide_transfer/checked_transition_watch.py',
    'wide_transfer/terminal_archive_rebinding.py', 'wide_transfer/recurrent_failure_budget_development.py',
    'wide_transfer/sequential_readout_entry.py', 'wide_transfer/live_terminal_repair_study.py',
    'wide_transfer/history-feedback-lock.json', 'wide_transfer/history-feedback-verdict.json',
    'wide_transfer/calendar-relabeling-lock.json', 'wide_transfer/calendar-relabeling-verdict.json',
    'wide_transfer/conditional-report-repair-lock.json', 'wide_transfer/conditional-report-repair-verdict.json',
)
TERMINAL = relocation.SETTLEMENT, relocation.calendar.RESERVE
MOTION = continuous.TETHER, continuous.SLIP, continuous.ELASTIC
REPORTS = readout.DIAGNOSIS, readout.INSPECTION
REFUSAL = continuous.REFUSAL
DRAW = 2042994
CASES = (*((family, law, DRAW) for family in (*TERMINAL, *MOTION, REPORTS[0]) for law in study.LAWS),
         *((REFUSAL, law, DRAW) for law in OUTSIDE), (REPORTS[1], 'dynamics', DRAW),
         (TERMINAL[0], 'dynamics', 2042957), (TERMINAL[1], 'dynamics', 2042957))


def fixture(family, law):
    if family in TERMINAL:
        design = relocation.FAMILIES[family]
        episodes, reference = relocation.calendar.episodes, relocation.calendar.reference
    elif family in REPORTS:
        design = readout.FAMILIES[family]
        episodes, reference = design.Episodes, readout.reference
    else:
        design = continuous.FAMILIES[family]
        episodes, reference = continuous.episodes, continuous.reference
    world = episodes(family, law, 0, 'disclosed-oracle-check')
    try:
        info = Family(world.interface.horizon, world.baseline, family != REFUSAL)
    finally:
        world.close()
    return SimpleNamespace(FAMILIES={family: info}, Episodes=episodes, reference=reference, ceiling=design.ceiling)


def replay(identity):
    family, law, _ = identity
    record = study.compare(fixture(family, law), identity)
    data = (json.dumps(record, sort_keys=True, allow_nan=False, separators=(',', ':')) + '\n').encode()
    arms = {}
    for arm, result in record['arms'].items():
        if result.get('refused'):
            arms[arm] = result
        else:
            arms[arm] = dict(gain=result['scores']['final']['gain'], cumulative=result['cumulative_gain'],
                             alarms=result['alarms'], attempts=[(trial['route'], trial['approval'], trial['archive'])
                                                              for trial in result['trials']])
    return dict(identity=identity, sha256=sha256(data).hexdigest(), arms=arms)


def reproduce(workers=2):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(replay, CASES))


def manifest():
    continuous.seal()
    relocation.seal()
    readout.seal()
    return {name: file_hash(ROOT / name) for name in SOURCES}


def verify():
    if read_json(LOCK) != manifest():
        raise ValueError('the learner or its preregistered qualification changed')
    return file_hash(LOCK)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    files = parser.add_mutually_exclusive_group(required=True)
    files.add_argument('--output', type=Path)
    files.add_argument('--disclosed-replays', type=Path)
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    digest = verify() if args.output is not None else None
    result = reproduce(args.workers)
    if args.disclosed_replays is not None:
        write_json(args.disclosed_replays, result)
    else:
        if json.loads(json.dumps(result)) != read_json(REPLAYS):
            raise ValueError('hosted disclosed histories differed from the frozen replays')
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.output, dict(learner=digest, replays=result))


if __name__ == '__main__':
    main()
