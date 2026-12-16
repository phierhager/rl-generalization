"""Solve the native finite inventory benchmark by exact integer probability sums."""

import argparse
from fractions import Fraction
from functools import cache
from math import nextafter
from pathlib import Path

from confirmatory.study import write_json
from wide_transfer.native_inventory import (CONTROLS, DEMAND_WEIGHTS, PERIODS, PROFIT_BASE, PROFIT_SHIFT, PROFIT_TARGET,
                                            SHIFTED_WEIGHTS, START, dispatch, outcome)


MODES = ("stationary", "dynamics", "objective", "observation", "actions")


def stock_policy(stock):
    shop = max(0, 3 - stock.shop - sum(stock.shop_queue))
    warehouse = max(0, 2 - stock.warehouse - sum(stock.warehouse_queue))
    return min(2, shop), min(1, warehouse)


def optimum(mode, periods=PERIODS):
    prices = PROFIT_SHIFT if mode == "objective" else PROFIT_BASE
    weights = SHIFTED_WEIGHTS if mode == "dynamics" else DEMAND_WEIGHTS
    denominator = tuple(sum(weights) ** remaining for remaining in range(periods + 1))

    @cache
    def responses(stock, request):
        order = dispatch(stock, request)
        return tuple(outcome(order, request, demand, prices) for demand in range(len(weights)))

    @cache
    def possible(stock, remaining):
        if not remaining:
            return 0, 0
        bounds = []
        for request in CONTROLS:
            for successor, profit in responses(stock, request):
                lowest, highest = possible(successor, remaining - 1)
                bounds.append((profit + lowest, profit + highest))
        return min(low for low, _ in bounds), max(high for _, high in bounds)

    @cache
    def count(stock, remaining, required, policy):
        lowest, highest = possible(stock, remaining)
        if required > highest:
            return 0
        if required <= lowest:
            return denominator[remaining]
        if policy == "oracle":
            candidates = CONTROLS
        elif policy == "stock":
            candidates = (stock_policy(stock),)
        else:
            candidates = ((0, 0),)
        best = 0
        for request in candidates:
            hits = sum(weight * count(successor, remaining - 1, required - profit, policy)
                       for weight, (successor, profit) in zip(weights, responses(stock, request), strict=True))
            best = max(hits, best)
            if best == denominator[remaining]:
                break
        return best

    scores = {name: Fraction(count(START, periods, PROFIT_TARGET, name), denominator[periods])
              for name in ("oracle", "stock", "no_order")}
    result = {name: dict(numerator=str(score.numerator), denominator=str(score.denominator), probability=float(score))
              for name, score in scores.items()}
    exact = Fraction(1, 4) + Fraction(3, 4) * scores["oracle"]
    upper = min(1.0, nextafter(float(exact), 1.0))
    result.update(oracle_payoff_upper=upper, stock_states=possible.cache_info().currsize, value_states=count.cache_info().currsize)
    responses.cache_clear()
    possible.cache_clear()
    count.cache_clear()
    return result


def witness(output):
    modes = {mode: optimum(mode) for mode in ("stationary", "dynamics", "objective")}
    modes.update(observation=modes["stationary"], actions=modes["stationary"])
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, modes)
    return modes


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(witness(parser.parse_args().output))
