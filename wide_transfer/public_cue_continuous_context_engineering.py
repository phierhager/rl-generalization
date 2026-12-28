"""Compare numerical feedback with and without an independently supported binary field."""

from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import product
import json
from random import Random
from statistics import mean
from unittest.mock import patch

import numpy as np

from wide_transfer import evidence_selected_control as discovery
from wide_transfer import history_conditioned_control as model
from wide_transfer import public_cue_transfer_external_panel as panel
from wide_transfer import readout_decision_selection as entry


FAMILY = panel.tasks.VANE
LAWS = 'stationary', 'dynamics', 'objective', 'actions'
SOURCE, SCREEN, FINAL = 48, 50, 15
DRAWS = range(2055940, 2055944)


@lru_cache(maxsize=16)
def indices(width):
    return np.triu_indices(width)


def quadratic(values):
    left, right = indices(values.shape[-1])
    return np.concatenate((np.ones((*values.shape[:-1], 1)), values,
                           values[..., left] * values[..., right]), axis=-1)


def parity_score(words, commands, radix):
    bits = (words // radix) % 2
    past, following = bits[:, :-1], bits[:, 1:]
    scores = []
    for fold in (slice(None, None, 2), slice(1, None, 2)):
        prior, changed = past[fold], (past != following)[fold]
        if not .15 <= prior.mean() <= .85:
            return None
        rates = []
        for sign in (0, 1):
            applied = commands[fold][prior == sign]
            switches = changed[prior == sign]
            probabilities = [switches[applied == choice].mean() for choice in np.unique(applied)
                             if (applied == choice).sum() >= 20]
            if len(probabilities) < 2:
                return None
            rates.append(max(probabilities) - min(probabilities))
        scores.append((float(changed.mean()), max(rates)))
    return tuple(max(metric) for metric in zip(*scores, strict=True))


def context_fit(words, actions, commands):
    alternatives = [(sum(check), radix, check) for radix in range(3, 129)
                    if (check := parity_score(words, actions, radix)) is not None and max(check) < .08]
    if not alternatives:
        return (), dict(model='unverified_binary_field')
    _, radix, support = min(alternatives)
    widths, target = (radix, 2), 1
    decoded = model.split_words(words, widths)
    center = decoded[model.TRAIN].mean(axis=(0, 1))
    scale = decoded[model.TRAIN].std(axis=(0, 1)).clip(.5)
    measured = (decoded - center) / scale
    indicators = (actions[..., None] == np.asarray(commands)).astype(float)
    fits = []
    for order in model.HISTORY_LENGTHS:
        features, next_state = model.temporal_data(measured, indicators, order)
        weights = model.fit_matrix(features[model.TRAIN], next_state[model.TRAIN], model.MOTION_RIDGE)
        error = np.square(features[model.SELECT] @ weights - next_state[model.SELECT]).mean()
        fits.append((float(error) + .003 * (order - 1), order, features, next_state, weights))
    _, order, features, next_state, weights = min(fits, key=lambda row: row[0])
    errors = np.square(features[model.CHECK] @ weights - next_state[model.CHECK]).mean(axis=(0, 1))
    proof = dict(widths=widths, held=errors.tolist(), support=support)
    if errors.max() > .65:
        return (), dict(proof, model='unverified_binary_motion')
    lower, upper = np.quantile(measured[model.TRAIN], [.01, .99], axis=(0, 1))
    command_history = np.broadcast_to(np.eye(len(commands))[:, None, :], (len(commands), order, len(commands)))
    history = np.zeros((len(commands), order, len(center)))
    for _ in range(8):
        following = (model.motion_features(history, command_history) @ weights).clip(lower, upper)
        history = np.concatenate((following[:, None, :], history[:, :order - 1, :]), axis=1)
    response = np.ptp(history[:, 0, :], axis=0)
    axes = tuple(int(axis) for axis in np.argsort(-response) if axis != target and response[axis] >= model.MIN_CONTROL_RESPONSE)
    if not axes or response[target] >= .15 * max(response):
        return (), dict(proof, model='binary_field_not_autonomous', response=response.tolist())
    fitted = tuple(map(tuple, model.fit_matrix(features, next_state, model.MOTION_RIDGE)))
    system = (widths, commands, tuple(center), tuple(scale), order, fitted,
              (tuple(lower), tuple(upper)), int(words.max()))
    return (system, target, axes), dict(proof, model='validated', response=response.tolist())


def source(law, seed):
    world = panel.Episodes(FAMILY, law, 0, f'{seed}:source')
    try:
        cap = world.pressure_capability()
        reference = panel.reference(world)
        commands = tuple(command for command in cap.allowed_commands if command != reference.fallback)
        actor = discovery.base.DeadlineController(model.Burst(commands, f'{seed}:source-random', reference.fallback))
        trials = discovery.Trials(world, cap, 22528, world.baseline, lambda _: world.raw)
        with patch.object(world, 'discovery_scope', True):
            records = trials.gather(actor, SOURCE, 'contexts')
        words, actions = zip(*(discovery.words_and_commands(trial) for trial, _ in records), strict=True)
        return np.asarray(words), np.asarray(actions), commands, world.spent
    finally:
        world.close()


def query(law, seed, fit, paid):
    world = panel.Episodes(FAMILY, law, 0, f'{seed}:selection')
    try:
        cap = world.pressure_capability()
        trials = discovery.Trials(world, cap, 22528 - paid, world.baseline, lambda _: world.raw)
        bank = [discovery.motion_rules(spec, 'directed') for spec in model.directed_candidates(*fit)] if fit else []
        rng = Random(seed)
        if len(bank) > SCREEN:
            bank = rng.sample(bank, SCREEN)
        actors = [discovery.restore(panel.reference(world), world.interface.horizon, rules, evidence=True) for rules in bank]

        def rank(indices, quota):
            per, remainder = divmod(quota, len(indices))
            tests = indices * per + rng.sample(indices, remainder)
            rng.shuffle(tests)
            scores = {index: [] for index in indices}
            for index in tests:
                result = trials.sample(actors[index], 'paired_decision_query')
                if result is None:
                    return []
                scores[index].append(result[1])
            return sorted(indices, key=lambda index: (-mean(scores[index]), index))

        with patch.object(world, 'discovery_scope', True):
            finalists = rank(list(range(len(bank))), SCREEN)[:3] if bank else []
            selected = rank(finalists, FINAL) if finalists else []
        rules = bank[selected[0]] if selected else ()
        selection = world.spent
    finally:
        world.close()
    with patch.object(entry, 'restore', discovery.restore), patch.object(entry.pressure, 'RESET_REPEATS', 16):
        audit = entry.admit_and_assess(panel, FAMILY, law, seed, rules, paid + selection)
    return dict(gain=audit['offered'], status=audit['audit']['status'], selection=selection, losses=audit['losses'])


def case(identity):
    law, draw = identity
    seed = f'disclosed-paired-binary-context:{draw}'
    with patch.object(model, 'quadratic', quadratic):
        words, actions, commands, spend = source(law, seed)
        original, before = model.fit_dynamics(words, actions, commands)
        separated, after = context_fit(words, actions, commands)
        static = (separated[0], None, separated[2]) if separated else ()
        options = zip(('original', 'static', 'context'), (original, static, separated), strict=True)
        arms = {name: query(law, seed, fit, spend) for name, fit in options}
    if all(value['status'] == 'approved' for value in arms.values()) and len({v['selection'] for v in arms.values()}) != 1:
        raise ValueError('the approved discovery arms must use exactly matched query budgets')
    return dict(law=law, draw=draw, initial=before, categorical=after, arms=arms)


if __name__ == '__main__':
    with ProcessPoolExecutor(max_workers=4) as pool:
        for row in pool.map(case, product(LAWS, DRAWS)):
            print(json.dumps(row, sort_keys=True), flush=True)
