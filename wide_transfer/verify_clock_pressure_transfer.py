"""Seal matched clock-aware planning and staggered pressure before choosing tasks."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

from confirmatory.study import file_hash, read_json, write_json
from wide_transfer import clock_pressure_transfer_runner as study
from wide_transfer import contextual_delay_transfer_external as current
from wide_transfer import protected_excitation_external as earlier
from wide_transfer.verify import ROOT


BASE = 'clock-pressure-transfer'
LOCK = ROOT / f'wide_transfer/{BASE}-learner-lock.json'
REPLAYS = ROOT / f'wide_transfer/{BASE}-disclosed-replays.json'
VERIFICATION = ROOT / 'wide_transfer/contextual-delay-transfer-external-verification.json'
DRAWS = (2270100, 2270101)
BEFORE_EXTERNAL = tuple(('recent', family, law, draw) for family in current.FAMILIES
                        for law in current.regimes(family) for draw in DRAWS)
PRIOR = tuple(('planning', family, law, draw) for family in (earlier.tasks.MODES, earlier.tasks.LATCH)
              for law in earlier.regimes(family) for draw in DRAWS)
INCIDENT = ('incident', current.tasks.PIGMENT, 'aliased', 2268465)
CASES = (*BEFORE_EXTERNAL, *PRIOR, INCIDENT)
FILES = (
    'WIDE_TRANSFER_CLOCK_PRESSURE_TRANSFER_FREEZE.md',
    '.github/workflows/wide-transfer-clock-pressure-transfer-freeze.yml',
    'wide_transfer/clock_pressure_transfer_runner.py',
    'wide_transfer/verify_clock_pressure_transfer.py',
    'wide_transfer/checked_factorized_live_development.py',
    'wide_transfer/checked_factorized_transition_development.py',
    'wide_transfer/clock_return_lookahead_development.py',
    'wide_transfer/clock_dependent_return_development.py',
    'wide_transfer/context_exogeneity_development.py',
    'wide_transfer/staggered_pressure_clock_development.py',
    'wide_transfer/uncovered_route_pressure_service.py',
    'wide_transfer/public_segment_count_transfer.py',
    'wide_transfer/contextual_delay_pressure_clock_development.py',
    'wide_transfer/contextual-pressure-clock-development.csv',
    'wide_transfer/contextual-pressure-incident-development.csv',
    VERIFICATION.relative_to(ROOT).as_posix(),
    REPLAYS.relative_to(ROOT).as_posix(),
)


def reproduce(identity):
    cohort, family, law, draw = identity
    design = earlier if cohort == 'planning' else current
    namespace = current.study.NAMESPACE if cohort == 'incident' else f'disclosed-clock-pressure-readiness:{cohort}'
    return dict(study.compare(design, (family, law, draw), namespace), cohort=cohort)


def readiness(rows):
    seen = {(row['cohort'], row['family'], row['law'], row['draw']) for row in rows}
    if seen != set(CASES) or len(rows) != len(CASES):
        raise ValueError('replay the complete disclosed roster before accepting a new one')
    timing, probes = set(), set()
    for row in rows:
        if set(row['arms']) != set(study.ARMS):
            raise ValueError('each disclosed test must exercise the four prospective arms')
        if row['family'] == current.REFUSAL:
            if any(trace != dict(refused=True, spent=0) for trace in row['arms'].values()):
                raise ValueError('both inadequate-protection modes must refuse before interacting')
            continue
        if any(trace['paid_loss'] or trace['scope_failure'] for trace in row['arms'].values()):
            raise ValueError('the matched methods must preserve paid scope on the readiness roster')
        if row['arms'][study.PRIMARY]['clock_pressure']['factor_checks']:
            timing.add(row['family'])
        if row['arms'][study.CHECKED_FULL]['sequence_renewals']:
            probes.add(row['family'])
    if not {earlier.tasks.MODES, earlier.tasks.LATCH} <= timing or len(probes) < 2:
        raise ValueError('readiness must exercise clock fitting and spread checks across mechanisms')


def manifest():
    report = read_json(VERIFICATION)
    previous_lock = current.lock()
    if (report['registration'] != previous_lock or report['shards'] != 240 or report['matched_draws'] != 15360
            or report['histories'] != 102 or report['byte_exact'] != 102):
        raise ValueError('authenticate the preceding full report and all independent replays first')
    return dict(preceding=previous_lock, sources={name: file_hash(ROOT / name) for name in FILES})


def verify():
    if read_json(LOCK) != manifest():
        raise ValueError('the prospective learner, pressure rule or threshold changed after freezing')
    return file_hash(LOCK)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    action = cli.add_mutually_exclusive_group(required=True)
    action.add_argument('--prepare-replays', action='store_true')
    action.add_argument('--seal', action='store_true')
    action.add_argument('--output', type=Path)
    cli.add_argument('--workers', default=2, type=int)
    args = cli.parse_args()
    if args.seal:
        readiness(read_json(REPLAYS))
        write_json(LOCK, manifest())
    else:
        digest = verify() if args.output else None
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            rows = list(pool.map(reproduce, CASES))
        readiness(rows)
        if args.prepare_replays:
            write_json(REPLAYS, rows)
        else:
            if json.loads(json.dumps(rows)) != read_json(REPLAYS):
                raise ValueError('the hosted readiness histories differ from the disclosed replay seal')
            args.output.parent.mkdir(parents=True, exist_ok=True)
            write_json(args.output, dict(learner=digest, replays=rows))
