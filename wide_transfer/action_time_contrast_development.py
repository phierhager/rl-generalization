"""Locate consequential action times from protected randomized histories."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from random import Random
from unittest.mock import patch

import numpy as np
from scipy.stats import rankdata

from confirmatory.study import write_csv
from wide_transfer import evidence_selected_control as protected
from wide_transfer import passive_schedule_context_development as passive
from wide_transfer import return_map_transfer_external as earlier
from wide_transfer import return_probe_structure_external as recent
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.return_probe_budget_learner import clock_actor


MELODY = next(family for family, law in recent.NOMINATIONS.items() if law == 'actions')
PANELS = {**dict.fromkeys(earlier.NOMINATIONS, earlier), MELODY: recent}
ARMS = 'evenly_spaced', 'observation_activity', 'randomized_action_contrast'
LAGS, SCOUTS, MOMENTS, SEPARATION = (1, 4), 48, 8, 3
NAMESPACE = 'disclosed-action-time-contrast'


def scout(design, family, law, seed):
    world = design.Episodes(family, law, 0, f'{seed}:scout')
    try:
        capability, reference = world.pressure_capability(), design.reference(world)
        histories, _ = passive.neutral_histories(world, reference)
        period, _ = passive.infer_period(histories)
        commands = tuple(command for command in capability.allowed_commands if command != reference.fallback)
        rng = Random(f'{seed}:randomized-actions')
        trials = passive.trials_for(world, SCOUTS)
        rows = []
        with patch.object(world, 'discovery_scope', True):
            for _ in range(SCOUTS):
                program = tuple(rng.choice(commands) for _ in range(world.interface.horizon))
                outcome = trials.sample(clock_actor(program, reference), 'randomized_action_time_scout')
                if outcome is None:
                    raise ValueError('use the full protected randomized scouting stream')
                words, actions = protected.words_and_commands(outcome[0], include_terminal=True)
                rows.append((words, actions))
        common = min(len(actions) for _, actions in rows)
        words = np.asarray([words[:common+1] for words, _ in rows], dtype=np.int64)
        actions = np.asarray([actions[:common] for _, actions in rows], dtype=np.int64)
        return words, actions, commands, period, world.interface.horizon, world.spent
    finally:
        world.close()


def contrasts(words, actions, commands, period):
    if period is not None:
        words = words % period
    points = min(actions.shape[1], words.shape[1]-max(LAGS))
    activity, scores = np.zeros(points), np.zeros(points)
    indicators = actions[:, :points, None] == np.asarray(commands)
    for lag in LAGS:
        origin, following = words[:, :points], words[:, lag:points+lag]
        change = origin != following
        activity += change.mean(axis=0)
        summaries = np.stack((following, following-origin, change), axis=-1)
        effects = []
        for fold in (slice(None, None, 2), slice(1, None, 2)):
            rank = rankdata(summaries[fold], axis=0)/len(summaries[fold])
            centered = rank-rank.mean(axis=0)
            assigned = indicators[fold]-1./len(commands)
            effects.append(np.einsum('ntg,ntc->tgc', centered, assigned)/len(rank))
        scores += np.sum(effects[0]*effects[1], axis=(1, 2))
    return activity, scores


def spaced(order):
    selected = []
    for candidate in order:
        if all(abs(candidate-other) >= SEPARATION for other in selected):
            selected.append(int(candidate))
            if len(selected) == MOMENTS:
                break
    if len(selected) != MOMENTS:
        raise ValueError('require the same number of usable intervention times in every comparison')
    return selected


class Intervention:
    guards, table = {}, {}

    def __init__(self, actor, position, length, commands):
        self.actor, self.position, self.length, self.commands = actor, position, length, commands
        self.representation, self.fallback = self, actor.fallback

    def start(self, observation):
        return 0, self.actor.representation.start(observation)

    def advance(self, state, action, observation):
        time, context = state
        return time+1, self.actor.representation.advance(context, action, observation)

    def action(self, state, remaining, abort=False):
        time, context = state
        wanted = self.actor.action(context, remaining, abort)
        if not abort and self.position <= time < self.position+self.length:
            if wanted in self.commands:
                return self.commands[(self.commands.index(wanted)+1) % len(self.commands)]
            return self.commands[0]
        return wanted

    def contradiction(self, _state, _action, _result):
        return False


def return_with_intervention(design, family, law, seed, commands, position, length):
    world = design.Episodes(family, law, 0, f'{seed}:separate_assessment')
    try:
        trials = passive.trials_for(world, 1)
        witness = design.witness(world, law)
        actor = DeadlineController(Intervention(witness, position, length, commands))
        with patch.object(world, 'discovery_scope', True):
            outcome = trials.sample(actor, 'matched_intervention_at_ranked_time')
        if outcome is None:
            raise ValueError('the diagnostic needs a complete authenticated outcome')
        return (outcome[1]-world.baseline)/(design.ceiling(family, law)-world.baseline)
    finally:
        world.close()


def compare(identity):
    family, law, draw = identity
    design = PANELS[family]
    seed = f'{NAMESPACE}:{family}:{draw}'
    words, actions, commands, period, horizon, charge = scout(design, family, law, seed)
    activity, score = contrasts(words, actions, commands, period)
    points = len(score)
    order = dict(evenly_spaced=np.rint(np.linspace(0, points-1, MOMENTS)).astype(int),
                 observation_activity=np.argsort(-activity, kind='stable'),
                 randomized_action_contrast=np.argsort(-score, kind='stable'))
    baseline = return_with_intervention(design, family, law, seed, commands, horizon, 0)
    cached, rows = {}, []
    for name, ranked in order.items():
        for position, duration in product(spaced(ranked), (1, 4)):
            if (position, duration) not in cached:
                cached[position, duration] = return_with_intervention(design, family, law, seed, commands, position, duration)
            delta = baseline-cached[position, duration]
            rows.append(dict(family=family, law=law, draw=draw, arm=name, position=position, length=duration,
                             inferred_period=period, scout_charge=charge, activity=float(activity[position]),
                             causal_score=float(score[position]), baseline_gain=baseline,
                             intervention_gain=baseline-delta, absolute_effect=abs(delta), effect=delta))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--first-draw', type=int, required=True)
    parser.add_argument('--draws', type=int, default=8)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    cases = product(PANELS, passive.LAWS, range(args.first_draw,args.first_draw+args.draws))
    with ProcessPoolExecutor(max_workers=4) as pool:
        write_csv(args.output, [row for group in pool.map(compare, cases) for row in group])
