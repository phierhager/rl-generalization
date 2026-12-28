"""Compare the joint counterfactual effect with both single-rule effects."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.feedback_composition import append, compile_program
from wide_transfer.feedback_composition_study import normalized_program
from wide_transfer.feedback_overlap_development import PANELS, dynamics_cases, simulate
from wide_transfer.scope_monitor_tasks import REVERSE, SECURE


def compare(row, panel):
    design, arm = PANELS[panel]
    repair = row['arms'][arm]['repair']
    if repair is None or repair['start'] < row['switch'] or repair['feedback'] is None:
        return ()
    family, draw = row['family'], row['draw']
    seed = f'feedback-interactions:{family}:{draw}'
    env = design.Episodes(family, 'dynamics', 0, f'{seed}:spec')
    try:
        floor, horizon = env.baseline, env.interface.horizon
        ref = DeadlineController(design.reference(env))
        rules = tuple(zip(env.task.feedback_tokens, (SECURE, REVERSE), strict=True))
    finally:
        env.close()
    predecessor = normalized_program(repair['parent'])
    start = repair['feedback']['start']
    policies = tuple(compile_program(ref, append(predecessor, start, component), horizon)
                     for component in ((), rules[:1], rules[1:], rules))
    results = []
    for label, law, condition in (('ordinary', 'dynamics', None), ('forced_benign', 'dynamics', (False, True)),
                                  ('forced_misdirected', 'misdirected', (False, True))):
        returns = [simulate(design, family, law, f'{seed}:assessment', policy, condition) for policy in policies]
        joint, harms, counts = [], [], ([], [], [], [])
        for paths in zip(*returns, strict=True):
            base, first, second, both = (path[-1] for path in paths)
            losses = [int(value < floor) for value in (base, first, second, both)]
            joint.append(both - first - second + base)
            harms.append(losses[3] - losses[1] - losses[2] + losses[0])
            for history, value in zip(counts, losses, strict=True):
                history.append(value)
        results.append(dict(family=family, draw=draw, world=label, gain_interaction=mean(joint), harm_interaction=mean(harms),
                            **{f'harm_{name}': mean(values) for name, values in zip(('base', 'first', 'second', 'both'), counts, strict=True)}))
    return results


def study(cue_role, composition, output, workers):
    combined = []
    for label, directory in (('cue_role', cue_role), ('composition', composition)):
        design, _ = PANELS[label]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            comparison = pool.map(partial(compare, panel=label), dynamics_cases(design, directory, 24), chunksize=2)
            combined.extend(row for result in comparison for row in result)
    groups = []
    combinations = sorted({(row['family'], row['world']) for row in combined})
    for family, law in combinations:
        group = [row for row in combined if (row['family'], row['world']) == (family, law)]
        keys = [key for key in group[0] if key not in ('family', 'draw', 'world')]
        groups.append(dict(family=family, world=law, draws=len(group), **{key: mean(row[key] for row in group) for key in keys}))
    write_csv(output, groups)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cue-role', type=Path, required=True)
    parser.add_argument('--composition', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=2)
    study(**vars(parser.parse_args()))
