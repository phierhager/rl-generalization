"""Schedule the native tasks with full state for independent gain comparisons."""

from itertools import combinations
from statistics import mean

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from confirmatory.study import write_csv
from wide_transfer.resource_panel import COMMANDS, JOBS, MACHINES, ResourceEpisodes, regimes


WITNESS_DRAWS = range(987000, 987032)


def exact_starts(machine_ids, durations, total_completion):
    operations = list(zip(*np.nonzero(durations >= 1), strict=True))
    lengths = [int(durations[op]) for op in operations]
    resources = [int(machine_ids[op]) for op in operations]
    order_pairs = [(i, j) for i, j in combinations(range(len(operations)), 2)
                   if resources[i] == resources[j] and operations[i][0] != operations[j][0]]
    n = len(operations)
    completion_variables = JOBS if total_completion else 1
    integer_variables = n + completion_variables
    width = integer_variables + len(order_pairs)
    cap = sum(lengths)
    rows, upper = [], []

    def limit(coefficients, bound):
        row = np.zeros(width)
        for column, value in coefficients.items():
            row[column] = value
        rows.append(row)
        upper.append(bound)

    last = {}
    for i, (job, _) in enumerate(operations):
        if job in last:
            preceding = last[job]
            limit({preceding: 1, i: -1}, -lengths[preceding])
        last[job] = i
    for job, end in last.items():
        limit({end: 1, n + (job if total_completion else 0): -1}, -lengths[end])
    for pair, (i, j) in enumerate(order_pairs, integer_variables):
        limit({i: 1, j: -1, pair: cap}, cap - lengths[i])
        limit({j: 1, i: -1, pair: -cap}, -lengths[j])

    costs = np.zeros(width)
    costs[n:integer_variables] = 1
    maxima = np.ones(width)
    maxima[:integer_variables] = cap
    solution = milp(costs, integrality=np.ones(width), bounds=Bounds(np.zeros(width), maxima),
                    constraints=LinearConstraint(rows, -np.inf, upper), options={"mip_rel_gap": 0})
    if not solution.success:
        raise ValueError(f"native optimum unavailable: {solution.message}")
    starts = np.rint(solution.x[:n]).astype(int)
    schedule = {}
    for i, ((job, _), start) in enumerate(zip(operations, starts, strict=True)):
        schedule.setdefault(start, [JOBS] * MACHINES)[resources[i]] = job
    return schedule, int(round(solution.fun))


def greedily_start(state):
    mask = np.asarray(state.action_mask)
    backlog = np.where(state.ops_mask, state.ops_durations, 0).sum(axis=1)
    commands = []
    for machine in range(MACHINES):
        legal = np.flatnonzero(mask[machine, :JOBS])
        commands.append(int(legal[backlog[legal].argmax()]) if len(legal) else JOBS)
    return tuple(commands)


def feasible(mode, draw):
    world = ResourceEpisodes("job_shop", mode, 0, f"resource-witness:{draw}")
    try:
        world.reset()
        optimum = None
        if mode != "dynamics":
            state = world.task.state
            schedule, optimum = exact_starts(np.asarray(state.ops_machine_ids), world.task.nominal, mode == "objective")
        for remaining in range(world.interface.horizon, 1, -1):
            tick = world.interface.horizon - remaining
            native = (greedily_start(world.task.state) if optimum is None
                      else tuple(schedule.get(tick, [JOBS] * MACHINES)))
            action = COMMANDS.index(native)
            if mode == "actions":
                action = (action - 1) % len(COMMANDS)
            _, outcome = world.step(action)
            if outcome.done:
                if optimum is not None:
                    completed = np.asarray(world.task.state.scheduled_times) + world.task.realized
                    completion = completed.max(axis=1)
                    actual = completion.sum() if mode == "objective" else int(completion.max())
                    if actual != optimum or outcome.reward <= world.baseline:
                        raise ValueError("native replay failed to attain the computed deterministic optimum")
                return outcome.reward, world.spent, optimum
        if optimum is not None:
            raise ValueError("deterministic native schedule did not finish within the registered horizon")
        return world.step(world.interface.fallback)[1].reward, world.spent, optimum
    finally:
        world.close()


def witness(output):
    output.mkdir(parents=True, exist_ok=True)
    rows, cells = [], []
    for mode in regimes("job_shop"):
        trials = [dict(regime=mode, draw=draw, value=value, interactions=spent, optimum_cost=optimum)
                  for draw in WITNESS_DRAWS for value, spent, optimum in (feasible(mode, draw),)]
        rows.extend(trials)
        costs = [row["optimum_cost"] for row in trials if row["optimum_cost"] is not None]
        cells.append(dict(regime=mode, draws=len(trials), completed=sum(row["value"] > 0.25 for row in trials),
                          value=mean(row["value"] for row in trials), interactions=mean(row["interactions"] for row in trials),
                          optimum_cost=mean(costs) if costs else None))
    write_csv(output / "draws.csv", rows)
    write_csv(output / "witness.csv", cells)
