"""Reuse a checked readout and successor payoff when fresh transitions justify repair."""

import numpy as np

from wide_transfer import checked_cyclic_readout as readout
from wide_transfer import checked_cyclic_return as state
from wide_transfer.cyclic_additive_repair_development import additive
from wide_transfer.cyclic_relative_credit_development import fit_reward
from wide_transfer.scope_monitor_tasks import KEEP


def repair_readout(episodes, previous, commands):
    split = len(episodes) // 2
    training, validation = episodes[:split], episodes[split:]
    prior = previous.readout
    layouts = [prior]
    layouts.extend(r for r in readout.readouts(readout.inventory(training)) if r != prior
                   and (r.size, r.groups, r.width, r.cues) == (prior.size, prior.groups, prior.width, prior.cues))
    counts = readout.inventory(validation)
    compatible = []
    for layout in layouts:
        if sum(n for word, n in counts.items() if layout.decode(word) is not None) < readout.MIN_COVERAGE * sum(counts.values()):
            continue
        observations, _, null = readout.revealed_changes(training, layout)
        edges = {key: values for key, values in observations.items() if key[1] in commands}
        changes = additive(edges, layout, commands)
        if changes is None:
            continue
        blind = {(cue, command): null[cue].most_common(1)[0][0] for cue, command in changes}
        matches, predicted, eligible = checks = readout.prediction_counts(validation, layout, changes)
        baseline = readout.prediction_counts(validation, layout, blind)
        if (eligible and predicted == matches and predicted >= readout.MIN_COVERAGE * eligible
                and baseline[1] == predicted and matches - baseline[0] >= readout.MIN_ACTION_GAIN * eligible):
            signature = readout.direction_signatures(episodes, layout, changes, commands)
            if compatible and signature != compatible[0][-1]:
                return None
            compatible.append((layout, changes, checks, baseline, signature))
    if not compatible:
        return None
    layout, changes, checks, baseline, _ = compatible[0]
    return readout.CheckedReadout(layout, changes, checks, baseline, len(compatible))


def offsets(mechanism, commands, anchor):
    r, changes = mechanism.readout, mechanism.changes
    differences = {tuple((changes[cue, command] - changes[cue, anchor]) % r.size for command in commands)
                   for cue in r.cues}
    return next(iter(differences)) if len(differences) == 1 else None


def repeated_choices(features, episodes, commands):
    evidence = state.independently_repeated(features, episodes)
    choices = {}
    for direction in range(features.fitted.readout.size):
        if (direction, features.reference) in evidence:
            indices = tuple(i for i, command in enumerate(commands) if (direction, command) in evidence)
            if len(indices) > 1:
                choices[direction] = indices
    return choices


def fit(episodes, commands, horizon, previous=None, previous_reward=None):
    cold = state.propose(episodes, commands, horizon)
    old = previous.features.fitted if previous is not None and previous.commands == commands else None
    if cold is None:
        if old is None or KEEP not in commands:
            return None, None, False
        mechanism = repair_readout(episodes, old, commands)
        if mechanism is None:
            return None, None, False
        features = state.Features(mechanism, commands, KEEP)
        choices = repeated_choices(features, episodes, commands)
        if not choices:
            return None, None, False
    else:
        features, choices = cold.features, cold.choices
        mechanism = features.fitted
    differences = offsets(mechanism, commands, features.reference)
    if differences is None:
        return cold, None, False

    # Reusing a payoff score requires the same coordinate layout and evidence that motion changed.
    reuse = (old is not None and previous_reward is not None and mechanism.readout == old.readout
             and mechanism.changes != old.changes)
    reward = (np.asarray(previous_reward) if reuse else fit_reward(episodes, mechanism, commands, horizon=horizon))
    size = mechanism.readout.size
    destinations = (np.arange(size)[:, None] + np.asarray(differences)[None, :]) % size
    weights = np.vstack((np.zeros(len(commands)), reward[destinations]))
    weights[:, features.indices[features.reference]] = 0.
    return state.Candidate(features, weights, choices, commands), tuple(map(float, reward)), bool(reuse)
