"""Development diagnostic of learned numerical action effects and rollout error."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import argparse
import json
from pathlib import Path

import numpy as np

from wide_transfer import interventional_motion_external_panel as tasks
from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.interventional_motion import Uniform, transitions
from wide_transfer.reset_receipt_development import authenticated_reset
from wide_transfer.transport_learner import CheckedTrials

DRAWS = (1958100, 1958101)
RESETS = 24
HORIZONS = (1, 4, 16)
REPRESENTATIONS = (('whole', 1), *((kind, radix) for kind, radix in product(('residue', 'quotient'), range(9, 129))))
RIDGE = 1e-4


def evidence(family, law, draw):
    seed = f'disclosed-checked-numeric-effects:{family}:{law}:{draw}'
    world = tasks.Episodes(family, law, 0, seed)
    try:
        cap = world.pressure_capability()
        base = tasks.reference(world)
        commands = tuple(action for action in cap.allowed_commands if action != base.fallback)
        checked = CheckedTrials(EvidenceEpisodes(world, world.read_before_action))
        actor = DeadlineController(Uniform(commands, base.fallback, f'{seed}:uniform'))
        paths = []
        for _ in range(RESETS):
            trial, raw, count, valid = authenticated_reset(world, checked, actor, cap.catalogue.ordinary,
                                                         world.baseline, lambda _:world.raw)
            if not valid or raw < world.baseline:
                raise ValueError('numeric effect training requires verified protected evidence')
            paths.append(np.asarray(transitions(trial), dtype=np.int64))
        return paths, commands, world.spent
    finally:
        world.close()


def project(raw, kind, radix):
    if kind == 'whole':
        return raw.astype(float)
    if kind == 'quotient':
        return (raw//radix).astype(float)
    return (raw%radix).astype(float)


def examples(paths, commands, horizon):
    rows = []
    action_map = dict(zip(commands, np.eye(len(commands)), strict=True))
    for path in paths:
        for start in range(1, len(path)-horizon+1):
            block = path[start-1:start+horizon]
            if not np.array_equal(block[:-1, 2], block[1:, 0]):
                continue
            past = (block[0, 0], block[0, 2])
            actions = [action_map[action] for action in block[:, 1]]
            rows.append((past, actions, block[-1, 2]))
    state, actions, target = map(np.asarray, zip(*rows, strict=True))
    return state, actions, target


def pair_models(batch, representation):
    initial, actions, target = batch
    state = project(initial, *representation)
    desired = project(target, *representation)
    center = float(state.mean())
    scale = float(state.std())
    if scale == 0:
        return None
    state = (state-center)/scale
    desired = (desired-center)/scale
    state = np.column_stack((state, np.ones(len(state))))
    acted = np.column_stack((state, actions.reshape(len(state), -1)))
    result = []
    for inputs in (state, acted):
        gram = inputs.T@inputs
        result.append(np.linalg.solve(gram+RIDGE*np.eye(gram.shape[0]), inputs.T@desired))
    return center, scale, *result


def check(model, batch, representation, horizon):
    if model is None:
        return (None, None)
    center, scale, baseline, control = model
    initial, actions, target = batch
    start = (project(initial, *representation)-center)/scale
    truth = (project(target, *representation)-center)/scale
    estimates = []
    for source, parameter in ((False, baseline), (True, control)):
        a, b = start.T
        for time in range(horizon):
            columns = [a, b, np.ones(len(a))]
            if source:
                columns.extend(actions[:, time:time+2].reshape(len(a), -1).T)
            updated = np.asarray(columns).T@parameter
            a, b = b, updated
        estimates.append(float(np.mean((b-truth)**2)))
    return tuple(estimates)


def screen(folds, representation):
    lifts = []
    signatures = []
    for left, right in ((0, 1), (1, 0)):
        fit = pair_models(folds[left], representation)
        simple, conditioned = check(fit, folds[right], representation, 1)
        if simple is None or simple < 1e-7:
            return None
        lifts.append((simple-conditioned)/simple)
        signatures.append(fit[-1][3:])
    agreement = float(signatures[0]@signatures[1])/(np.linalg.norm(signatures[0])*np.linalg.norm(signatures[1])+1e-12)
    return min(lifts) if agreement > .5 else None


def case(identity):
    family, law, draw = identity
    paths, commands, spent = evidence(*identity)
    folds = [examples(paths[offset::3], commands, 1) for offset in range(3)]
    ranked = [(rank, rep) for rep in REPRESENTATIONS if (rank:=screen(folds, rep)) is not None]
    if not ranked:
        return dict(identity=identity, spent=spent, selected=None)
    fit_paths = [path for index, path in enumerate(paths) if index%3 != 2]
    fit_examples = examples(fit_paths, commands, 1)
    validation = {horizon:examples(paths[2::3], commands, horizon) for horizon in HORIZONS}
    rank, chosen = max(ranked)
    tested = {}
    for label, representation in (('selected', chosen), ('whole', ('whole', 1))):
        model = pair_models(fit_examples, representation)
        tested[label] = {horizon:check(model, validation[horizon], representation, horizon) for horizon in HORIZONS}
    return dict(identity=identity, spent=spent, representation=chosen, validation_effect_lift=rank,
                observations=len(folds[2][0]), errors=tested)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    cases = [(family, law, draw) for family, edit in tasks.NOMINATIONS.items() for law in ('stationary', edit) for draw in DRAWS]
    with ProcessPoolExecutor(max_workers=3) as pool, args.output.open('w', encoding='utf-8') as output:
        for row in pool.map(case, cases):
            print(json.dumps(row, sort_keys=True), file=output)
