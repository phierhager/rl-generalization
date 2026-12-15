"""Calculate the offline gain frontier when a controller can guard its own history."""

import argparse
from collections import defaultdict
from functools import cache
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

from confirmatory.study import write_csv
from wide_transfer import offline_concurrent_binding_development as task
from wide_transfer import offline_concurrent_harm_bound as study
from wide_transfer.concurrent_fault_information_bound import COMPLETION_BONUS, PER_CYCLE, WAIT


STATES = task.known.STATES
INITIAL = tuple((i, 0, 0, False) for i in range(len(STATES)))
STRESS_LEVELS = 0., .05, .1, .2, .35, .5, .75, 1.


def commands(mapping, index):
    action = mapping[index]
    return (action, WAIT) if action != WAIT else (WAIT,)


def apply_choice(node, action, mapping):
    index, correct, streak, exposed = node
    return (correct + (action != WAIT and action == mapping[index]),
            task.exposure_step(streak, STATES[index], action), exposed or action != WAIT)


def terminal_reward(correct):
    return PER_CYCLE * correct + COMPLETION_BONUS * (correct == task.HORIZON)


@cache
def successors(index, action):
    return tuple((nxt, probability) for nxt, (_, probability) in enumerate(task.state_transitions(STATES[index], action))
                 if probability)


@cache
def guard_value(mapping, optimize):
    """Evaluate either immediate veto or backward planning under a zero-trigger rule."""
    @cache
    def evaluate(left, node):
        index, correct, _, _ = node
        if left == 0:
            return terminal_reward(correct)
        values = []
        for action in commands(mapping, index):
            after = apply_choice(node, action, mapping)
            if after[1] < 3:
                values.append(sum(p * evaluate(left - 1, (nxt, *after)) for nxt, p in successors(index, action)))
                if not optimize:
                    break
        return max(values)

    return sum(evaluate(task.HORIZON, node) for node in INITIAL) / len(INITIAL)


@cache
def occupancy(mapping):
    """Enumerate feasible public histories and represent their state-action flow."""
    frontier = set(INITIAL)
    rows, columns, coefficients, starts = [], [], [], []
    rewards, stresses, triggers, exposures = [], [], [], []
    indices = {node: i for i, node in enumerate(INITIAL)}
    next_index = len(indices)
    starts.extend([1 / len(INITIAL)] * len(indices))
    for time in range(task.HORIZON):
        next_indices = {}
        for node in sorted(frontier):
            for action in commands(mapping, node[0]):
                column = len(rewards)
                rows.append(indices[node])
                columns.append(column)
                coefficients.append(1.)
                after = apply_choice(node, action, mapping)
                if time == task.HORIZON - 1:
                    correct, streak, exposed = after
                    triggered = streak == 3
                    ordinary = terminal_reward(correct)
                    rewards.append(float(ordinary))
                    stresses.append(float(-task.STRESS_LOSS if triggered else ordinary))
                    triggers.append(float(triggered))
                    exposures.append(float(exposed))
                    continue

                rewards.append(0.)
                stresses.append(0.)
                triggers.append(0.)
                exposures.append(0.)
                for nxt, probability in successors(node[0], action):
                    target = (nxt, *after)
                    if target not in next_indices:
                        next_indices[target] = next_index
                        next_index += 1
                        starts.append(0.)
                    rows.append(next_indices[target])
                    columns.append(column)
                    coefficients.append(-float(probability))
        indices = next_indices
        frontier = set(indices)
    matrix = coo_matrix((coefficients, (rows, columns)), shape=(len(starts), len(rewards))).tocsr()
    return matrix, np.asarray(starts), *(np.asarray(v) for v in (rewards, stresses, triggers, exposures))


@cache
def solve(mapping, upper, eta):
    matrix, starts, nominal, stressed, trigger, exposure = occupancy(mapping)
    lower = nominal + upper * (stressed - nominal)
    constraint = upper * trigger - float(task.HARM_CAP) * exposure
    out = linprog(-lower, A_ub=[constraint], b_ub=[0.], A_eq=matrix, b_eq=starts, method='highs')
    if not out.success:
        raise ValueError(out.message)
    if abs(matrix @ out.x - starts).max() > 1e-8 or constraint @ out.x > 1e-8:
        raise ValueError('invalid policy flow')
    p_trigger, p_exposure = float(trigger @ out.x), float(exposure @ out.x)
    conditional = p_trigger / p_exposure if p_exposure else 0.
    return dict(certified_gain=float(lower @ out.x), actual_gain=float((nominal + eta * (stressed - nominal)) @ out.x),
                reach_trigger=p_trigger, exposure=p_exposure, conditional_harm=eta * conditional,
                conditional_upper=upper * conditional)


def known_binding_frontier():
    ordinary, stress, trigger = task.nominal_and_stressed(task.TARGET)
    zero_trigger = guard_value(task.TARGET, True)
    immediate_veto = guard_value(task.TARGET, False)
    for upper in STRESS_LEVELS:
        optimum = solve(task.TARGET, upper, upper)
        assert optimum['certified_gain'] >= float(zero_trigger) - 1e-8
        if upper == 1.:
            assert abs(optimum['certified_gain'] - float(zero_trigger)) < 1e-8
        yield dict(upper=upper, nominal_program_gain=float(ordinary + upper * (stress - ordinary)),
                   nominal_program_harm=float(trigger) * upper, immediate_veto=float(immediate_veto),
                   optimal_veto=float(zero_trigger), **optimum)


def evaluate(histories, shocks, eta):
    for count, mapping, _, exposures, losses in study.log_measurements(histories, shocks, eta):
        upper = study.upper_binomial(losses, exposures, study.ALPHA) if exposures else 1.
        static, _, _ = study.choose(mapping, upper)
        yield dict(logs=count, loss_rate=eta, rate_upper=upper, static_gain=static,
                   immediate_veto=float(guard_value(mapping, False)), optimal_veto=float(guard_value(mapping, True)),
                   **solve(mapping, upper, eta))


def experiment(first, draws):
    for draw, logger, histories, shocks in study.matched_logs(first, draws, 'disclosed-concurrent-causal-guard'):
        for eta in study.LOSS_RATES:
            for result in evaluate(histories, shocks, eta):
                yield dict(draw=draw, logger=logger, **result)


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row['logger'], row['loss_rate'], row['logs']].append(row)
    for (logger, eta, count), cases in sorted(groups.items()):
        yield dict(logger=logger, loss_rate=eta, logs=count, draws=len(cases),
                   **{k: mean(r[k] for r in cases) for k in ('static_gain', 'immediate_veto', 'optimal_veto',
                                                            'certified_gain', 'actual_gain', 'conditional_harm',
                                                            'conditional_upper')},
                   over_harm=mean(r['conditional_harm'] > .05 + 1e-8 for r in cases))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--frontier', type=Path, required=True)
    cli.add_argument('--first-draw', type=int)
    cli.add_argument('--draws', type=int, default=256)
    cli.add_argument('--output', type=Path)
    cli.add_argument('--summary', type=Path)
    settings = cli.parse_args()
    write_csv(settings.frontier, list(known_binding_frontier()))
    if settings.first_draw is not None:
        rows = list(experiment(settings.first_draw, settings.draws))
        write_csv(settings.output, rows)
        write_csv(settings.summary, list(summarize(rows)))
