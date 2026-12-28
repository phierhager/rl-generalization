"""Count discovery, planning and repair stages in the authenticated rooted panel."""

import argparse
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import public_rooted_composition as composition
from wide_transfer import public_rooted_role_evaluation as study
from wide_transfer import targeted_role_stage_attribution as targeted


def report(source):
    with patch.object(targeted, 'study', study):
        groups = targeted.read_cases(source)
        for (family, law), rows in sorted(groups.items()):
            for arm in study.ARMS:
                histories = [row['arms'][arm] for row in rows]
                for phase in ('initial', 'repair'):
                    ordinary = targeted.summarize(rows, arm, phase)
                    records = [case['trials'][:1] if phase == 'initial' else
                               tuple(trial for trial in case['trials'] if trial['start'] >= row['switch'])
                               for row, case in zip(rows, histories, strict=True)]
                    tree = sum(any(trial['tree'] is True for trial in trials) for trials in records)
                    root_queries = sum(any(trial['root_queries'] > 0 for trial in trials) for trials in records)
                    approved = {route: sum(any(trial['approval'] and trial['route'] == composition.TAG
                                               and trial['tree_mode'] == route for trial in trials) for trials in records)
                                for route in ('root_only', 'all_roles')}
                    cue_alarms = sum(any(cause == 'checked_role_cue_changed' and time >= row['switch']
                                         for time, cause in case['alarms'])
                                     for row, case in zip(rows, histories, strict=True)) if phase == 'repair' else None
                    yield dict(family=family, law=law, arm=arm, phase=phase, tree=tree, root_queries=root_queries,
                               passive_approvals=approved['root_only'], direct_approvals=approved['all_roles'],
                               cue_alarms=cue_alarms, **ordinary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    write_csv(args.output, list(report(args.source)))
