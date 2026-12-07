"""Score a feasible native planner using the learner's public token histories."""

import argparse
from collections import Counter
from fractions import Fraction
from functools import cache
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.stats import beta

from confirmatory.study import write_csv
from wide_transfer.inventory_panel import FAMILY, InventoryEpisodes
from wide_transfer.inventory_study import ORACLE, lock, oracle_bounds
from wide_transfer.native_inventory import (CONTROLS, DEMAND_WEIGHTS, FLOOR, PERIODS, PROFIT_BASE, PROFIT_TARGET, START,
                                            dispatch, outcome)


MODES = ("stationary", "observation")
ARMS = ("full_state", "public_belief")
DRAWS = range(998100, 998228)


def continuation_scores():
    denominator = tuple(sum(DEMAND_WEIGHTS) ** n for n in range(PERIODS + 1))

    @cache
    def transitions(stock):
        choices = [dispatch(stock, order) for order in CONTROLS]
        return tuple(tuple(outcome(shipment, order, demand, PROFIT_BASE) for demand in range(len(DEMAND_WEIGHTS)))
                     for shipment, order in zip(choices, CONTROLS, strict=True))

    @cache
    def limits(stock, remaining):
        if not remaining:
            return 0, 0
        possible = [(profit, limits(next_stock, remaining - 1)) for action in transitions(stock) for next_stock, profit in action]
        return min(profit + bounds[0] for profit, bounds in possible), max(profit + bounds[1] for profit, bounds in possible)

    @cache
    def optimum(stock, remaining, required):
        low, high = limits(stock, remaining)
        if required <= low:
            return denominator[remaining]
        if required > high:
            return 0
        return max(scores(stock, remaining, required))

    def scores(stock, remaining, required):
        return tuple(sum(weight * optimum(next_stock, remaining - 1, required - profit)
                         for weight, (next_stock, profit) in zip(DEMAND_WEIGHTS, action, strict=True))
                     for action in transitions(stock))

    probability = Fraction(optimum(START, PERIODS, PROFIT_TARGET), denominator[PERIODS])
    return transitions, scores, probability


def public_readout(stock, profit, period, hidden):
    arrivals = (0, 0, 0, 0, 0) if hidden else (*stock.shop_queue, *stock.warehouse_queue)
    return np.asarray((period, stock.shop, stock.warehouse, *arrivals, profit))


def observe(belief, encoder, hidden, period, action, token, transitions):
    compatible = Counter()
    for (stock, profit), multiplicity in belief.items():
        previous = public_readout(stock, profit, period, hidden)
        for weight, (after, net) in zip(DEMAND_WEIGHTS, transitions(stock)[action], strict=True):
            current = public_readout(after, profit + net, period + 1, hidden)
            encoder.previous = previous
            if token is None or encoder.read(current, revision=hidden) == token:
                compatible[after, profit + net] += weight * multiplicity
    if not compatible:
        raise ValueError("the independently executed public observation had no compatible inventory history")
    return compatible


def best_action(scores):
    return max(range(len(scores)), key=scores.__getitem__)


def score(mode, arm, draw, transitions, values, measure_regret=False):
    native_mode = "observation" if mode == "time_only" else mode
    world = InventoryEpisodes(FAMILY, native_mode, 0, f"native-inventory-belief:{draw}")
    try:
        world.reset()
        hidden = native_mode == "observation"
        # This separate encoder predicts only tokens the learner interface could emit.
        encoder = type(world.task.encoder)(world.task.encoder.low, world.task.encoder.high)
        belief, sizes, conflicts = Counter({(START, 0): 1}), [], 0
        regret = 0.0
        for period in range(PERIODS):
            remaining = PERIODS - period
            if arm == "full_state":
                belief = Counter({(world.task.stock, world.task.profit): 1})
            predictions = [(count, values(stock, remaining, PROFIT_TARGET - profit))
                           for (stock, profit), count in belief.items()]
            combined = tuple(sum(count * candidate[index] for count, candidate in predictions) for index in range(len(CONTROLS)))
            action = best_action(combined)
            if measure_regret:
                informed = sum(count * max(candidate) for count, candidate in predictions)
                regret += (informed - combined[action]) / (belief.total() * sum(DEMAND_WEIGHTS) ** remaining)
            if len(predictions) > 1:
                shared = set(range(len(CONTROLS)))
                for _, candidate in predictions:
                    highest = max(candidate)
                    shared.intersection_update(index for index, score in enumerate(candidate) if score == highest)
                conflicts += not shared
            sizes.append(len(belief))
            _, outcome = world.step(action)
            if outcome.done:
                row = dict(mode=mode, arm=arm, draw=draw, returned=outcome.reward, optimal_action_conflicts=conflicts,
                           largest_belief=max(sizes), ambiguous_decisions=sum(size > 1 for size in sizes))
                if measure_regret:
                    row["directional_regret"] = regret
                return row
            if arm == "public_belief":
                token = None if mode == "time_only" else outcome.observation
                belief = observe(belief, encoder, hidden, period, action, token, transitions)
    finally:
        world.close()
    raise ValueError("native inventory witness did not finish by the registered terminal outcome")


def study(mode, output):
    lock()
    transitions, values, optimum = continuation_scores()
    payoff = Fraction(1, 4) + Fraction(3, 4) * optimum
    if not float(payoff) <= oracle_bounds()[mode] <= np.nextafter(float(payoff), 1):
        raise ValueError(f"the native value check disagreed with the payoff in {ORACLE.name}")
    rows = [score(mode, arm, draw, transitions, values) for draw in DRAWS for arm in ARMS]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    cells = []
    for arm in ARMS:
        group = [row for row in rows if row["arm"] == arm]
        successes = sum(row["returned"] > FLOOR for row in group)
        lower = float(beta.ppf(0.025 / (len(MODES) * len(ARMS)), successes, len(group) - successes + 1)) if successes else 0.0
        cells.append(dict(mode=mode, arm=arm, draws=len(group), successes=successes, value=mean(r["returned"] for r in group),
                          fraction_of_oracle_gain=(successes / len(group)) / float(optimum),
                          fraction_of_oracle_gain_lower=lower / float(optimum),
                          **{field: mean(r[field] for r in group) for field in
                             ("optimal_action_conflicts", "largest_belief", "ambiguous_decisions")}))
    write_csv(output / "inventory-belief-witness.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    study(args.mode, args.output)
