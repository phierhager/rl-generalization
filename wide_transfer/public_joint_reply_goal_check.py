"""Compare ways to discover terminal objectives after recovering joint replies."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import clock_context_motion_external as design
from wide_transfer import public_joint_reply_commitments as goal
from wide_transfer import public_joint_reply_development as replies
from wide_transfer import randomized_return_rules_study as protected


REPLY_FIT, TOTAL = 20000, 30000
FAMILY, TAG = design.tasks.CODING, 'joint_reply_commitments'


def restore(reference, _horizon, rules, *, evidence=False):
    (tag, frame, model, commands, table), _ = rules[0]
    if tag != TAG or not evidence:
        raise ValueError('only the authenticated joint reply controller is used in this pilot')
    chooser = lambda request, word, _: table[request][word]
    return replies.DeadlineController(goal.Claims(reference, commands, frame, model, chooser))


def compare(identity, *, stop_when_identified=True, compare_displacement=False):
    law, draw = identity
    seed = f'disclosed-joint-reply-goals:{draw}'
    results = []
    arms = (('random_structural', False, False), ('adaptive', True, False))
    if compare_displacement:
        arms = (*arms, ('adaptive_displacement', True, True))
    for arm, adaptive, prefer_displacement in arms:
        world = design.Episodes(FAMILY, law, 0, f'{seed}:train')
        try:
            reference, capability = design.reference(world), world.pressure_capability()
            commands = tuple(sorted(set(capability.allowed_commands) - {reference.fallback}))
            with patch.object(world, 'discovery_scope', True):
                frame, model, preparation = replies.fit(world, reference, capability, seed, REPLY_FIT)
                table, search = (goal.fit(world, reference, capability, frame, model, REPLY_FIT, seed,
                                          adaptive=adaptive, stop_when_identified=stop_when_identified,
                                          prefer_displacement=prefer_displacement) if model else
                                 (None, dict(status=preparation['status'], interactions=0)))
            charged = world.spent
        finally:
            world.close()
        if charged != preparation['charge'] + search['interactions']:
            raise ValueError('reply discovery and terminal query charges must account for the complete history')

        rules = ()
        sentinel, sentinel_charge, trials = None, 0, ()
        if table is not None:
            rules = (((TAG, frame, model, commands, tuple(tuple(map(int, row)) for row in table)), ()),)
            with patch.multiple(protected, design=design, RELEASE_BUDGET=TOTAL):
                sentinel, sentinel_charge, trials = protected.sentinel(FAMILY, law, seed, charged)
        with patch.object(protected.audit, 'restore', restore):
            scored = protected.audit.admit_and_assess(design, FAMILY, law, seed, rules if sentinel is None else (),
                                                       charged + sentinel_charge)
        entry = scored.pop('audit')
        scored.pop('mode')
        if scored['charged'] > TOTAL:
            raise ValueError('release work exceeded the metered interaction budget')
        results.append(dict(law=law, draw=draw, arm=arm,
                            discovery=preparation['status'], discovery_charge=preparation['charge'],
                            **search, proposed=bool(rules), sentinel_status=sentinel,
                            sentinel_losses=sum(line[1] < scored['floor'] for line in trials),
                            admission=entry['status'], **scored))
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--first-draw', required=True, type=int)
    parser.add_argument('--draws', default=8, type=int)
    parser.add_argument('--laws', nargs='+', default=['observation', 'dynamics'])
    parser.add_argument('--full-query-budget', action='store_true')
    parser.add_argument('--compare-displacement', action='store_true')
    args = parser.parse_args()
    identities = product(args.laws, range(args.first_draw, args.first_draw + args.draws))
    with ProcessPoolExecutor(max_workers=4) as pool:
        evaluate = partial(compare, stop_when_identified=not args.full_query_budget,
                           compare_displacement=args.compare_displacement)
        write_csv(args.output, [row for group in pool.map(evaluate, identities) for row in group])
