"""Compute sparse payoff discovery under the protected nonrepeating logger."""

import argparse
from pathlib import Path
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import terminal_structure_external_tasks as tasks


def qualifying_deliveries(task):
    """Track the accepted delivery count and the logger's last command."""
    actions = task.actions
    columns = {command: index for index, command in enumerate(actions)}
    switch = (np.ones((len(actions), len(actions)))-np.eye(len(actions)))/(len(actions)-1)
    probabilities = np.zeros((task.deliveries+1, len(actions)))
    probabilities[0, :] = 1/len(actions)
    previous = 0
    for time, event in sorted(task.events.items()):
        if event not in (tasks.DELIVERY_A, tasks.DELIVERY_B):
            continue
        probabilities = probabilities @ np.linalg.matrix_power(switch, time-previous)
        delivered = columns[task.controls[event]]
        probabilities[1:, delivered] = probabilities[:-1, delivered].copy()
        probabilities[0, delivered] = 0.
        previous = time
    return float(probabilities[task.minimum:].sum())


def evaluate():
    rows = []
    for draw in range(64):
        task = tasks.DihedralSettlement(f'dihedral-witness-density:{draw}', 'stationary')
        try:
            task.reset_stratum('stationary', False, 0)
            qualified = qualifying_deliveries(task)
            # Every open-loop action path permutes the initially uniform state.
            positive = qualified/(2*task.size)
            rows.append(dict(witness_draw=draw, qualifying_delivery_probability=qualified,
                             positive_probability=positive, any_positive_in_112=1-(1-positive)**112))
        finally:
            task.close()
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    output = parser.parse_args().output
    rows = evaluate()
    write_csv(output, rows)
    print(f'Mean chance of a positive payoff within 112 trials is {mean(row["any_positive_in_112"] for row in rows):.6%}.')
