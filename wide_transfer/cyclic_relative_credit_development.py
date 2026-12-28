"""Test whether a fitted successor-state reward score survives a controlled dynamics repair."""

import argparse
from pathlib import Path
from statistics import mean

import numpy as np

from confirmatory.study import write_json
from wide_transfer import checked_cyclic_readout as checked
from wide_transfer import cyclic_additive_repair_development as repair
from wide_transfer import cyclic_readout_development as disclosed
from wide_transfer import history_return_contrast_development as terminal
from wide_transfer import phase_guard_value as phase
from wide_transfer.live_replicated_scope_transfer_external_tasks import COMMANDS, TRACK, PhaseUnwrapping
from wide_transfer.scope_monitor_tasks import KEEP


REPAIR_RESETS = 8


def fit_reward(episodes, mechanism, commands, *, horizon=PhaseUnwrapping.horizon):
    readout = mechanism.readout
    indices = {command: index for index, command in enumerate(commands)}
    active = [command for command in commands if command != KEEP]
    basis = np.eye(readout.size)
    design = np.zeros((len(episodes), readout.size))
    for row, episode in enumerate(episodes):
        for (goal, cue, revealed, prediction), command in zip(checked.path(episode, readout, mechanism.changes),
                                                            episode[1]):
            state = revealed if revealed is not None else prediction
            if state is None or command not in indices:
                continue
            possible = np.zeros((len(commands), readout.size))
            for option in active:
                destination = (state + mechanism.changes[cue, option] - goal) % readout.size
                possible[indices[option]] = basis[destination]
            design[row] += possible[indices[command]] - possible.mean(axis=0)
    design /= horizon
    design -= design.mean(axis=0)
    payout = np.asarray([value for _, _, value in episodes])
    gram = design @ design.T + terminal.PENALTY * np.eye(len(episodes))
    return design.T @ np.linalg.solve(gram, payout - payout.mean())


def value(weights, readout, changes, law):
    """Score a frozen reward head with the known disclosed dynamics for adjudication."""
    multiplier = 2 if law == 'dynamics' else 1
    offsets = np.array((*PhaseUnwrapping.shifts, 0))[:, None, None, None] * multiplier
    next_phase = (phase.PHASE + phase.TICK + offsets) % phase.PHASES
    goal = (phase.GOAL + (law == 'objective') * 4) % phase.PHASES
    difference = (next_phase - goal) % phase.PHASES
    distance = np.minimum(difference, phase.PHASES - difference)
    payoff = phase.MEAN_GRADE * np.exp(-.48 * (distance - distance[:-1].min(axis=0)))
    payoff[-1] = 0.
    choice = np.empty(payoff.shape[1:], dtype=int)
    for state in range(phase.PHASES):
        for target in range(phase.PHASES):
            for clock, tick in enumerate(phase.TICKS):
                word = (target * 5 + tick + 2) * (phase.PHASES + 1) + state
                group, cue, observed = readout.decode(word)
                scores = [weights[(observed + changes[cue, command] - group) % readout.size]
                          for command in COMMANDS]
                choice[state, target, clock] = np.argmax((*scores, 0.))
    future = np.zeros((phase.PHASES, phase.PHASES))
    for _ in range(phase.TURNS):
        action_values = payoff + future[next_phase, phase.GOAL]
        current = np.take_along_axis(action_values, choice[None], axis=0)[0].mean(axis=2)
        future = (1. - phase.GOAL_REFRESH) * current + phase.GOAL_REFRESH * current.mean(axis=1, keepdims=True)
    return float(current.mean() / phase.TURNS)


def engineering():
    original, calibration_commands, charged = disclosed.training(TRACK, 'stationary')
    mechanism = checked.identify(original, calibration_commands)
    if mechanism is None:
        raise ValueError('initial reward fitting needs a checked readout')
    readout = mechanism.readout
    reward = fit_reward(original, mechanism, calibration_commands)
    altered, repair_commands, _ = disclosed.training(TRACK, 'dynamics')
    repaired_values = []
    for start in range(0, len(altered), REPAIR_RESETS):
        split = start + REPAIR_RESETS // 2
        training, validation = altered[start:split], altered[split:start + REPAIR_RESETS]
        observed = repair.observed(training, readout, repair_commands)
        updates = repair.additive(observed, readout, repair_commands)
        if repair.exact_predictions(validation, readout, updates):
            repaired_values.append(value(reward, readout, updates, 'dynamics'))
    return dict(initial_episodes=len(original), initial_interactions=charged, repair_resets=REPAIR_RESETS,
                attempted_repairs=len(altered) // REPAIR_RESETS, checked_repairs=len(repaired_values),
                stationary=value(reward, readout, mechanism.changes, 'stationary'),
                stale_after_dynamics=value(reward, readout, mechanism.changes, 'dynamics'),
                stale_after_objective=value(reward, readout, mechanism.changes, 'objective'),
                repaired_mean=mean(repaired_values) if repaired_values else None, repaired=repaired_values)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    write_json(args.output, engineering())
