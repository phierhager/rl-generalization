"""Check rooted role composition and repair under disclosed arbitrary edits."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import public_graph_transfer_evaluation as graph_evaluation
from wide_transfer import public_role_graph_external as design
from wide_transfer import public_rooted_composition as composition
from wide_transfer import public_rooted_role_transfer as rooted
from wide_transfer import public_spin_structure_engineering as engineering
from wide_transfer import public_targeted_role_evaluation as target


NAMESPACE = 'disclosed-paired-live-rooted-composition'


def compare(identity):
    intervention, family, law, draw = identity
    panel = engineering.spin if family == engineering.spin.NAME else design
    case = family, law, draw
    cue_watch = intervention in ('cue_watch', 'cue_guard')
    require_cues = intervention == 'cue_guard'
    with patch.object(graph_evaluation.method, 'restore', rooted.restore):
        if cue_watch:
            control = partial(rooted.run, cue_watch=require_cues)
            with patch.object(target.method, 'run', control):
                reference = target.compare(panel, case, namespace=NAMESPACE)['arms'][target.PRIMARY]
        else:
            reference = target.compare(panel, case, namespace=NAMESPACE)['arms'][target.PRIMARY]
        with patch.object(target.method, 'run', partial(rooted.run, cue_watch=cue_watch, require_cues=require_cues)):
            staged = target.compare(panel, case, namespace=NAMESPACE)['arms'][target.PRIMARY]
    rows = []
    modes = ('cue_watch', 'cue_guard') if require_cues else (
        ('rooted_portfolio', 'cue_watch') if cue_watch else ('targeted_roles', 'rooted_portfolio'))
    for arm, result in zip(modes, (reference, staged), strict=True):
        if result.get('refused'):
            rows.append(dict(family=family, law=law, draw=draw, arm=arm, refused=True, spent=result['spent']))
            continue
        early, final = (result['scores'][clock] for clock in ('early', 'final'))
        rows.append(dict(family=family, law=law, draw=draw, arm=arm, refused=False,
                         early=early['gain'], final=final['gain'], active=final['active'],
                         cumulative=result['cumulative_gain'], exposure=result['exposed'],
                         raw_loss=result['raw_loss'], paid_loss=result['paid_loss'], scope_failure=result['scope_failure'],
                         rooted_certificates=sum(trial['approval'] and trial['route'] == composition.TAG
                                                 for trial in result['trials']),
                         cue_alarms=sum(reason == 'checked_role_cue_changed' for _, reason in result['alarms']),
                         archive_rebinds=sum(trial['approval'] and trial['graph_archive'] == 'rebound'
                                             for trial in result['trials']),
                         recertified=result['recertified'], charged=result['spent']))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=3)
    option = parser.add_mutually_exclusive_group()
    option.add_argument('--cue-watch', action='store_true')
    option.add_argument('--cue-guard', action='store_true')
    args = parser.parse_args()
    if args.cue_guard:
        roster = product(('cue_guard',), (design.tasks.FANOUT,), design.regimes(design.tasks.FANOUT), range(2087600, 2087608))
    elif args.cue_watch:
        roster = product(('cue_watch',), (design.tasks.FANOUT,), design.regimes(design.tasks.FANOUT), range(2086980, 2086996))
    else:
        roster = (*product(('portfolio',), (design.tasks.FANOUT,), design.regimes(design.tasks.FANOUT), range(2086960, 2086968)),
                  *product(('portfolio',), (engineering.spin.NAME, design.tasks.LINKAGE), ('stationary', 'observation'),
                           range(2086968, 2086972)),
                  *product(('portfolio',), (design.REFUSAL,), design.regimes(design.REFUSAL), (2086973,)))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for batch in pool.map(compare, roster, chunksize=2) for row in batch])
