"""Measure which changed update directions additive structure can identify."""

import argparse
from collections import defaultdict
from pathlib import Path

from confirmatory.study import write_json
from wide_transfer import checked_cyclic_readout as checked
from wide_transfer import cyclic_scope_change_development as disclosed
from wide_transfer.live_replicated_scope_transfer_external_tasks import TRACK


BUDGETS = 8, 12, 16, 24, 32, 48
MIN_CYCLES = 2


def observed(log, readout, commands):
    evidence, _, _ = checked.revealed_changes(log, readout)
    return {key: counts for key, counts in evidence.items() if key[1] in commands}


def additive(edges, readout, commands):
    """Identify action effects by differences of potentials on a connected graph."""
    expected = {(cue, action) for cue in readout.cues for action in commands}
    nodes = {(0, cue) for cue in readout.cues} | {(1, action) for action in commands}
    cycles = len(edges) - len(nodes) + 1
    if cycles < MIN_CYCLES or any(len(counts) != 1 for counts in edges.values()):
        return None
    graph = defaultdict(list)
    for (cue, action), values in edges.items():
        delta = next(iter(values))
        first, second = (0, cue), (1, action)
        graph[first].append((second, -delta))
        graph[second].append((first, delta))
    root = min(nodes)
    queue, potential = [root], {root: 0}
    for current in queue:
        for neighbor, change in graph[current]:
            value = (potential[current] + change) % readout.size
            if neighbor not in potential:
                potential[neighbor] = value
                queue.append(neighbor)
            elif potential[neighbor] != value:
                return None
    if set(potential) != nodes:
        return None
    return {(cue, command): (potential[0, cue] - potential[1, command]) % readout.size for cue, command in expected}


def exact_predictions(episodes, readout, changes):
    if changes is None:
        return False
    matches, predicted, eligible = checked.prediction_counts(episodes, readout, changes)
    return eligible > 0 and matches == predicted == eligible


def engineering():
    stationary, charge = disclosed.fit('stationary')
    if stationary is None:
        raise ValueError('require a checked pre-edit readout')
    readout = stationary.features.fitted.readout
    episodes, commands, repair_charge = disclosed.disclosed.training(TRACK, 'dynamics')
    expected = {(cue, command) for cue in readout.cues for command in commands}
    cases = []
    for budget in BUDGETS:
        for start in range(0, len(episodes) - budget + 1, budget):
            split = start + budget // 2
            training, validation = episodes[start:split], episodes[split:start + budget]
            edges = observed(training, readout, commands)
            motion = additive(edges, readout, commands)
            table = ({key: next(iter(counts)) for key, counts in edges.items()}
                     if set(edges) == expected and all(len(counts) == 1 for counts in edges.values()) else None)
            existing = checked.updates(training, readout, commands)
            repeated = checked.updates(validation, readout, commands)
            repeated_agrees = existing is not None and repeated is not None and existing[0] == repeated[0]
            placebo = [(words, pressed[1:] + pressed[:1], reward) for words, pressed, reward in validation]
            cases.append(dict(resets=budget, start=start, learned_edges=len(edges),
                              predicted_unseen_edges=len(set(observed(validation, readout, commands)) - set(edges)),
                              table=exact_predictions(validation, readout, table),
                              repeated_table=bool(repeated_agrees and exact_predictions(validation, readout, existing[0])),
                              additive=exact_predictions(validation, readout, motion),
                              placebo=exact_predictions(placebo, readout, motion)))
    return dict(original_interactions=charge, available_repair_interactions=repair_charge, cases=cases)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    write_json(args.output, engineering())
