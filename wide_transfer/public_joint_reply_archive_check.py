"""Compare cold and archived joint-reply repair with independent admission."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import repeat
from pathlib import Path
from statistics import mean
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import public_joint_reply_archive as retention
from wide_transfer import public_joint_reply_goal_check as fixed


design, replies, decisions = fixed.design, fixed.replies, fixed.goal
protected = fixed.protected
LAWS = 'observation', 'actions', 'objective', 'dynamics', 'aliased'


def acquire(law, seed, old=None, *, backoff=False):
    world = design.Episodes(fixed.FAMILY, law, 0, f'{seed}:fit')
    try:
        reference, cap = design.reference(world), world.pressure_capability()
        commands = tuple(sorted(set(cap.allowed_commands) - {reference.fallback}))
        with patch.object(world, 'discovery_scope', True):
            if old is None:
                frame, model, structure = replies.fit(world, reference, cap, seed, fixed.REPLY_FIT)
                table, proof = (decisions.fit(world, reference, cap, frame, model, fixed.REPLY_FIT, seed,
                                               adaptive=True, prefer_displacement=True) if model
                                else (None, dict(status=structure['status'], interactions=0)))
                if world.spent != structure['charge'] + proof['interactions']:
                    raise ValueError('meter cold collection by its source and decision stages')
            else:
                frame, model, table, proof = retention.preserved(world, reference, cap, fixed.REPLY_FIT, seed, old,
                                                                  backoff=backoff)
                if world.spent != proof['interactions']:
                    raise ValueError('meter refreshed collection exactly once')
        charged, ordinary = world.spent, cap.catalogue.ordinary
    finally:
        world.close()

    bank = () if table is None else (
        ((fixed.TAG, frame, model, commands, tuple(tuple(map(int, row)) for row in table)), ()),
    )
    sentinel, extra = None, 0
    if bank:
        with patch.multiple(protected, RELEASE_BUDGET=fixed.TOTAL, design=design):
            sentinel, extra, _ = protected.sentinel(fixed.FAMILY, law, seed, charged)
    with patch.object(protected.audit, 'restore', fixed.restore):
        result = protected.audit.admit_and_assess(design, fixed.FAMILY, law, seed, bank if sentinel is None else (),
                                                   charged + extra)
    entry = result.pop('audit')
    result.pop('mode')
    archive = None
    if result['approved']:
        _, _, _, _, selected = bank[0][0]
        observed = [raw - result['floor'] for mode, raw, _, valid in entry['entry_evidence'] if mode == ordinary and valid]
        archive = retention.Archive(frame, model, commands, selected, mean(observed))
    if result['charged'] > fixed.TOTAL:
        raise ValueError('the repair and independent admission must share their preassessment budget')
    return archive, dict(result, search_status=proof['status'], charged_fit=charged, proposed=bool(bank),
                         admitted=entry['status'], sentinel=sentinel, hypotheses=proof.get('hypotheses'),
                         queries=proof.get('queries'), surviving=proof.get('remaining_rules'),
                         archive_queries=proof.get('archive_queries'), expanded=proof.get('expanded'))


def case(draw, laws, *, compare_backoff=False):
    seed = f'disclosed-joint-reply-rebind:{draw}'
    old, initial = acquire('stationary', f'{seed}:before')
    records = []
    for law in laws:
        _, fresh = acquire(law, f'{seed}:after')
        records.append(dict(draw=draw, law=law, arm='cold', previous=bool(old), **fresh))
        if old:
            _, repaired = acquire(law, f'{seed}:after', old)
        else:
            repaired = dict(approved=False, charged=0, offered=0., search_status='no_admitted_archive', losses=0)
        records.append(dict(draw=draw, law=law, arm='archive', previous=bool(old),
                            previous_gain=initial['offered'], **repaired))
        if compare_backoff:
            if old:
                _, repaired = acquire(law, f'{seed}:after', old, backoff=True)
            records.append(dict(draw=draw, law=law, arm='archive_backoff', previous=bool(old),
                                previous_gain=initial['offered'], **repaired))
    return records


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--first-draw', type=int, required=True)
    parser.add_argument('--draws', type=int, default=12)
    parser.add_argument('--laws', nargs='+', choices=LAWS, default=list(LAWS))
    parser.add_argument('--compare-backoff', action='store_true')
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=4) as pool:
        evaluate = partial(case, compare_backoff=args.compare_backoff)
        rows = [row for group in pool.map(evaluate, range(args.first_draw, args.first_draw + args.draws), repeat(args.laws))
                for row in group]
    write_csv(args.output, rows)
