"""Evaluate structural and raw reading guards on the disclosed phase engineering case."""

import argparse
from collections import Counter
from math import isclose
from pathlib import Path
from unittest.mock import patch

import numpy as np

from confirmatory.study import write_json
from wide_transfer import checked_cyclic_return as model
from wide_transfer import cyclic_readout_development as disclosed
from wide_transfer import local_scope_observation_support as support
from wide_transfer import local_scope_replicated_reading_support as guard
from wide_transfer import local_scope_supplied_state as prior
from wide_transfer import phase_guard_value as exact
from wide_transfer.live_replicated_scope_transfer_external_tasks import COMMANDS, PhaseUnwrapping
from wide_transfer.scope_monitor_tasks import KEEP


MOVES = (*COMMANDS, KEEP)
SHAPE = exact.PAYOUT.shape[1:]
GOAL = np.broadcast_to(exact.GOAL, SHAPE)
RELATIVE = (exact.PHASE + exact.TICK - exact.GOAL) % exact.PHASES


def align(episodes, actor):
    """Compare the learned coordinates with the supplied phase law for scoring only."""
    relation, reverse = {}, {}
    for observations, actions, _ in episodes:
        memory, previous = None, KEEP
        learned = actor.features.start(actor.features.word(observations[0]))
        for age, command in enumerate(actions):
            reading = PhaseUnwrapping.decode_observation(observations[age])
            memory = PhaseUnwrapping.remember(reading, memory, previous, 'observation')
            phase, tick = memory
            target = reading // (PhaseUnwrapping.size + 1) // 5
            expected = (phase + tick - target) % PhaseUnwrapping.size
            inferred = actor.features.direction(learned)
            if (inferred is None or relation.setdefault(expected, inferred) != inferred
                    or reverse.setdefault(inferred, expected) != expected):
                raise ValueError('the discovered state must agree with the supplied coordinate up to relabeling')
            learned = actor.features.advance(learned, command, actor.features.word(observations[age + 1]))
            previous = command
    if len(relation) != PhaseUnwrapping.size:
        raise ValueError('the engineering fit must identify every phase decision coordinate')
    return np.array([MOVES.index(actor.command(relation[coordinate])) for coordinate in range(exact.PHASES)])


def measure(policy, known, observed, observed_pairs, *, raw_guard):
    phase_goal = np.full((exact.PHASES, exact.PHASES), 1. / exact.PHASES ** 2)
    rewards = out_of_guard = unseen_reading = unseen_pair = 0.
    for age in range(exact.TURNS):
        reveal = exact.PULSE if age else 1.
        arrivals = np.zeros_like(phase_goal)
        for public, probability in ((exact.PULSE_CODE, reveal), (exact.HIDDEN_CODE, 1. - reveal)):
            readings = np.broadcast_to(public, SHAPE)
            familiar = np.isin(readings, known)
            chosen = np.where(familiar, policy[RELATIVE], len(MOVES) - 1) if raw_guard else policy[RELATIVE]
            scheduled = chosen[None, ...]
            mass = np.broadcast_to(phase_goal[:, :, None] * probability / len(exact.TICKS), SHAPE)
            rewards += float(np.sum(np.take_along_axis(exact.PAYOUT, scheduled, axis=0)[0] * mass))
            next_phase = np.take_along_axis(exact.NEXT, scheduled, axis=0)[0]
            np.add.at(arrivals, (next_phase, GOAL), mass)
            active = chosen != len(MOVES) - 1
            out_of_guard += float(mass[active & ~familiar].sum())
            unseen_reading += float(mass[active & ~np.isin(readings, observed)].sum())
            unseen_pair += float(mass[active & ~np.isin(readings * len(MOVES) + chosen, observed_pairs)].sum())
        phase_goal = (1. - exact.GOAL_REFRESH) * arrivals + exact.GOAL_REFRESH * arrivals.mean(axis=1, keepdims=True)
        if not isclose(float(phase_goal.sum()), 1., rel_tol=0., abs_tol=1.e-12):
            raise ValueError('the exact occupancy propagation must preserve probability mass')
    return dict(gain=rewards / exact.TURNS, active_outside_reading_guard=out_of_guard / exact.TURNS,
                active_unseen_reading=unseen_reading / exact.TURNS, active_unseen_pair=unseen_pair / exact.TURNS)


def fitted_engineering_case():
    episodes, commands, charged = disclosed.training(*prior.PHASE)
    actor = model.propose(episodes, commands, PhaseUnwrapping.horizon)
    if actor is None or len(actor.supported) != exact.PHASES:
        raise ValueError('the disclosed engineering fits require all recurrent phase directions')
    policy = align(episodes, actor)
    with patch.object(guard.prior.model, 'LIMIT', support.WIDTH):
        frequency = guard.prior.model.public_features(episodes).labels
    known = sorted(set(frequency) | guard.recurring_words(episodes))
    visits = [(word, command) for observations, pressed, _ in episodes
              for word, command in zip(observations[:-1], pressed, strict=True)]
    observed = sorted({word for word, _ in visits})
    observed_pairs = sorted({word * len(MOVES) + MOVES.index(command) for word, command in visits})
    cells = {(direction, command) for direction in actor.supported for command in commands}
    split = len(episodes) // 2
    independent = []
    for fold in (episodes[:split], episodes[split:]):
        counts = Counter(cell for words, actions, _ in fold
                         for cell in set(model.episode_cells(actor.features, words, actions)))
        independent.append(min(counts[cell] for cell in cells))
    return dict(actor=actor, policy=policy, known=known, observed=observed, observed_pairs=observed_pairs,
                charged=charged, episodes=len(episodes), min_projected_pair_support=independent)


def engineering():
    case = fitted_engineering_case()
    policy, known, observed, observed_pairs = (case[field] for field in ('policy', 'known', 'observed', 'observed_pairs'))
    raw = measure(policy, known, observed, observed_pairs, raw_guard=True)
    semantic = measure(policy, known, observed, observed_pairs, raw_guard=False)
    raw_upper = exact.guarded_value(set(known), optimize=True)
    oracle = exact.guarded_value(None, optimize=True)
    if raw['gain'] > raw_upper + 1.e-12 or semantic['gain'] > oracle + 1.e-12:
        raise ValueError('the fitted policy must respect the independent backward value bounds')
    return dict(reserve=prior.RESERVED, fitting_interactions=case['charged'], fitting_episodes=case['episodes'],
                supported_decision_states=len(case['actor'].supported), seen_readings=len(observed), guarded_readings=len(known),
                min_projected_pair_support=case['min_projected_pair_support'],
                raw_guard=raw, state_guard=semantic, raw_guard_upper=raw_upper, oracle=oracle)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    write_json(args.output, engineering())
