"""Bound the expected payoff of a controller in the frozen allocation task."""

import argparse
from decimal import Decimal
from fractions import Fraction
from itertools import product
from pathlib import Path

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import checked_progress_market as market
from wide_transfer import checked_progress_panel as design


FAMILY = "latent_collateral_allocation"
REGISTRATION = "97a972a7bd3056b80e45d42dfa10d8f43f9ff4ceedbb4681650940578fe3ed84"
VALUE_UNIT = 10**9
FACTOR_UNIT = 10**12
OUTCOME_WEIGHT = 10**7
READOUT_WEIGHT = 10**5
THIRD = round(100 * market.THIRD_DECISION)
POSITIONS = tuple(tuple(round(100 * weight) for weight in order) for order in market.POSITIONS if order is not None)
INFORMATION = ("previous_regime", "current_regime")


def returns(regime, mode):
    """Use integer weights for the simultaneous shock and independent signed returns."""
    shock = 85 if regime == "dynamics" else 65
    downside = round(1000 * market.SHOCK)
    move = round(1000 * market.MOVE)
    yield shock * 10000, (downside, downside)
    probabilities = tuple(round(100 * market.positive_probability(asset, mode, regime)) for asset in range(2))
    for signs in product((1, -1), repeat=2):
        p, q = (chance if sign > 0 else 100 - chance for sign, chance in zip(signs, probabilities, strict=True))
        yield (1000 - shock) * p * q, tuple(sign * move for sign in signs)


def readouts(regime, information):
    """Return joint weights of the observed signal and current regime given the previous regime."""
    switch = round(1000 * market.switch_rate(regime))
    accuracy = round(100 * market.quote_accuracy(regime))
    signals = (None,) if information == "previous_regime" and regime == "observation" else (0, 1)

    def emission(signal, now):
        if information == "current_regime":
            return 100 * (signal == now)
        if signal is None:
            return 100
        return accuracy if signal == now else 100 - accuracy

    return tuple(tuple(tuple((1000 - switch if last == now else switch) * emission(signal, now)
                             for now in range(2)) for signal in signals) for last in range(2))


def fee_divisor(regime, old, new):
    rate = Fraction(12, 1000) if regime == "dynamics" else Fraction(75, 10000)
    net_turnover = sum(abs(before - after) for before, after in zip(old, new, strict=True))
    return 1 + rate * Fraction(net_turnover, 100)


def round_factor(capital, factor):
    if factor == 1:
        return capital
    # An extra unit of the factor grid covers arithmetic in the native double precision update.
    scaled_up = -(-FACTOR_UNIT * factor.numerator // factor.denominator) + 1
    return (capital * scaled_up + FACTOR_UNIT - 1) // FACTOR_UNIT


def bounded_market(regime, information, grid, horizon=market.HORIZON):
    """Round accumulated capital and each Bellman average upward on fixed integer grids."""
    if grid < 100 or grid % 100 or horizon < 2 or information not in INFORMATION:
        raise ValueError("the bound needs a whole-percent capital grid, a valid horizon and a specified readout")
    objective = regime == "objective"
    goal_percent = 28 if objective else 38
    first = grid * 60 // 100
    margin = round(100 * market.MARGIN) * grid // 100
    cap = grid * (100 + goal_percent) // 100
    capital = np.arange(first, cap + 1, dtype=np.int64)
    minimum = np.arange(margin, grid + 1, dtype=np.int64) if objective else np.array([margin], dtype=np.int64)

    excess = np.clip(((capital - grid) * 100 * VALUE_UNIT + grid * goal_percent - 1) // (grid * goal_percent), 0, VALUE_UNIT)
    penalty = np.clip(((12 * minimum - 7 * grid) * VALUE_UNIT + 4 * grid - 1) // (4 * grid), 0, VALUE_UNIT)
    if not objective:
        penalty[:] = VALUE_UNIT
    terminal = (excess[:, None] * penalty[None, :] + VALUE_UNIT - 1) // VALUE_UNIT
    fees = [[fee_divisor(regime, old, new) for new in POSITIONS] for old in POSITIONS]
    transitions = {}
    for mode in range(2):
        branches = tuple(returns(regime, mode))
        if sum(mass for mass, _ in branches) != OUTCOME_WEIGHT:
            raise ValueError("the market outcomes do not form a probability law")
        for holding, weights in enumerate(POSITIONS):
            draws = []
            for mass, moves in branches:
                change = sum(weight * move for weight, move in zip(weights, moves, strict=True))
                gross_factor = Fraction(100_000 + change, 100_000)
                gross = round_factor(capital, gross_factor)
                payable = np.clip(gross, margin, cap)
                lower_watermark = np.minimum(payable[:, None], minimum[None, :]) - margin
                charged = [np.clip(round_factor(capital, gross_factor / divisor), first, cap) - first
                           for divisor in fees[holding]]
                earned = terminal[payable[:, None] - first, lower_watermark]
                ending = np.where(gross[:, None] < margin, 0, earned)
                absorbed = np.logical_or(gross < margin, gross >= cap)
                draws.append((mass, charged, lower_watermark, ending, absorbed))
            transitions[mode, holding] = draws

    # A state carries the current post-settlement position and the position due next.
    # If no order is due next, the due position equals the current position.
    size = len(POSITIONS)
    index = np.arange(size)
    signals = readouts(regime, information)
    value = np.empty((2, size, size, *terminal.shape), dtype=np.int64)
    for holding in range(size):
        last = [sum(mass * ending for mass, _, _, ending, _ in transitions[mode, holding])
                for mode in range(2)]
        last_date = [(gain + OUTCOME_WEIGHT - 1) // OUTCOME_WEIGHT for gain in last]
        for previous_mode, quotes in enumerate(signals):
            weighted = sum(p0 * last_date[0] + p1 * last_date[1] for p0, p1 in quotes)
            value[previous_mode, holding] = np.minimum(VALUE_UNIT, (weighted + READOUT_WEIGHT - 1) // READOUT_WEIGHT + 1)

    for _ in range(horizon - 2):
        result = np.empty_like(value)
        for holding in range(size):
            hold_values, order_values = [], []
            for mode in range(2):
                total = np.zeros_like(value[mode])
                for mass, charged, lows, ending, absorbed in transitions[mode, holding]:
                    for next_holding, next_capital in enumerate(charged):
                        remaining = value[mode, next_holding][:, next_capital[:, None], lows]
                        total[next_holding] += mass * np.where(absorbed[None, :, None], ending[None, :, :], remaining)
                gain = (total + OUTCOME_WEIGHT - 1) // OUTCOME_WEIGHT
                keep = gain[index, index]
                # A two-date order overrides the pending order. A three-date order queues behind it.
                order = ((100 - THIRD) * keep[None, :] + THIRD * gain + 99) // 100
                hold_values.append(keep)
                order_values.append(order)
            for previous_mode, quotes in enumerate(signals):
                combined = np.zeros_like(hold_values[0])
                for p0, p1 in quotes:
                    keep = p0 * hold_values[0] + p1 * hold_values[1]
                    submit = (p0 * order_values[0] + p1 * order_values[1]).max(axis=1)
                    combined += np.maximum(keep, submit)
                result[previous_mode, holding] = np.minimum(VALUE_UNIT, (combined + READOUT_WEIGHT - 1) // READOUT_WEIGHT + 1)
                result[previous_mode, holding, :, -1, :] = terminal[-1, :]
        value = result

    # Give the initial controller the mode of a fictitious preceding period.
    # Symmetric regime transitions preserve the original uniform reset distribution.
    starting = value[:, 0, 0, grid - first, len(minimum) - 1]
    return int((int(starting[0]) + int(starting[1]) + 1) // 2)


def exact_two_date_value(regime, information):
    """Enumerate a single order with rational returns for the two-date verification case."""
    rate = Fraction(str(market.switch_rate(regime)))
    target = Fraction(38, 100)
    best = []
    for allocation in POSITIONS:
        if not any(allocation):
            best.append((Fraction(0), Fraction(0)))
            continue
        fee = fee_divisor(regime, POSITIONS[0], allocation)
        following = []
        for mode in range(2):
            total = Fraction(0)
            for mass, moves in returns(regime, mode):
                multiplier = 1 + Fraction(sum(action * move for action, move in zip(allocation, moves, strict=True)), 100_000)
                equity = multiplier / fee
                gain = max(Fraction(0), (equity - 1) / target)
                total += Fraction(mass, OUTCOME_WEIGHT) * min(Fraction(1), gain)
            following.append(total)
        best.append(tuple((1 - rate) * following[mode] + rate * following[1 - mode] for mode in range(2)))
    reset = sum(max(p0 * left + p1 * right for left, right in best)
                for quotes in readouts(regime, information) for p0, p1 in quotes)
    return reset * Fraction(100 - THIRD, 200 * READOUT_WEIGHT)


def study(output):
    if design.lock() != REGISTRATION:
        raise ValueError("the oracle calculation needs the original delayed-allocation dynamics")
    exact_grid = 10_000
    for regime in ("stationary", "dynamics", "observation"):
        for source in INFORMATION:
            if not 0 <= bounded_market(regime, source, 100, horizon=2) <= 1:
                raise ValueError("an order settled before its second date")
            exact = exact_two_date_value(regime, source)
            rounded = Fraction(bounded_market(regime, source, exact_grid, horizon=3), VALUE_UNIT)
            # Two equity roundings, the largest gross multiplier, and the payoff slope.
            if not 0 <= rounded - exact <= Fraction(6, exact_grid):
                raise ValueError("the rounded two-date calculation failed an exact enumeration")

    rows = []
    for regime in design.regimes(FAMILY):
        bins = 400 if regime == "objective" else 2000
        bounds = {source: bounded_market(regime, source, bins) for source in INFORMATION}
        if not 0 <= bounds[INFORMATION[0]] <= bounds[INFORMATION[1]] <= VALUE_UNIT:
            raise ValueError("revealing the current regime narrowed the upper comparison")
        for source, value in bounds.items():
            rows.append(dict(family=FAMILY, regime=regime, information=source, equity_bins_per_unit=bins,
                             normalized_gain_upper=Decimal(value) / VALUE_UNIT,
                             oracle_payout_upper=Decimal(VALUE_UNIT + 3 * value) / (4 * VALUE_UNIT),
                             beneath_ceiling_target_80=5 * value < 4 * VALUE_UNIT,
                             beneath_ceiling_target_90=10 * value < 9 * VALUE_UNIT))
    output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(output, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    study(parser.parse_args().output)
