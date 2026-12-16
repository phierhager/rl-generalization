"""Small finite port of the pinned OR-Gym lost-sales replenishment process.

The event order follows OR-Gym InvManagement-v1 at 0b18d16e569e2db70.
The upstream license is in or_gym_license.txt.
"""

from itertools import product
from random import Random
from typing import NamedTuple

import numpy as np

from wide_transfer.typed_portfolio import NumericalTokens


PERIODS = 16
HORIZON = PERIODS + 1
CONTROLS = tuple(product(range(3), range(2)))
FLOOR = 0.25
PROFIT_TARGET = 32
DEMAND_WEIGHTS = (25, 50, 25)
SHIFTED_WEIGHTS = (9, 42, 49)
PROFIT_BASE = (8, 2, 2, 1, 1, 1)
PROFIT_SHIFT = (8, 2, 4, 1, 2, 0)


class Supply(NamedTuple):
    shop: int
    warehouse: int
    shop_queue: tuple[int, int]
    warehouse_queue: tuple[int, int, int]


START = Supply(3, 2, (0, 0), (0, 0, 0))


def dispatch(stock, request):
    shop, warehouse, arriving_shop, arriving_warehouse = stock
    request_shop, order_warehouse = request
    filled_shop = min(request_shop, warehouse)
    available_shop = shop + arriving_shop[0]
    final_warehouse = warehouse + arriving_warehouse[0] - filled_shop
    supply = Supply(available_shop, final_warehouse, (arriving_shop[1], filled_shop),
                    (*arriving_warehouse[1:], order_warehouse))
    return supply, filled_shop, order_warehouse


def outcome(shipment, order, demand, prices):
    stock, filled_shop, order_warehouse = shipment
    price, cost, lost_customer, lost_order, holding_shop, holding_warehouse = prices
    units = min(demand, stock.shop)
    following = Supply(stock.shop - units, stock.warehouse, stock.shop_queue, stock.warehouse_queue)
    profit = (price * units - cost * order_warehouse - lost_customer * (demand - units)
              - lost_order * (order[0] - filled_shop) - holding_shop * following.shop
              - holding_warehouse * following.warehouse)
    return following, profit


def terminal(profit):
    return 1.0 if profit >= PROFIT_TARGET else FLOOR


class Inventory:
    actions = tuple(range(len(CONTROLS)))
    feedback = ((0, 4), (0, 1))

    def __init__(self, source):
        self.rng = Random(source)
        lower = (0, 0, 0, 0, 0, 0, 0, 0, -4096)
        upper = (PERIODS, START.shop + 2 * PERIODS, START.warehouse + PERIODS, 2, 2, 1, 1, 1, 16 * PERIODS)
        self.encoder = NumericalTokens(np.asarray(lower), np.asarray(upper))

    def read(self, regime, active):
        hidden = regime == "observation" and active
        queues = (*self.stock.shop_queue, *self.stock.warehouse_queue)
        if hidden:
            queues = (0,) * len(queues)
        public = np.asarray((self.period, self.stock.shop, self.stock.warehouse, *queues, self.profit))
        return self.encoder.read(public, revision=hidden)

    def reset(self, regime, active):
        self.stock, self.period, self.profit = START, 0, 0
        self.encoder.reset()
        return self.read(regime, active)

    def step(self, action, regime, active):
        weight = SHIFTED_WEIGHTS if regime == "dynamics" and active else DEMAND_WEIGHTS
        demand = self.rng.choices((0, 1, 2), weights=weight)[0]
        request = CONTROLS[action]
        if regime == "actions" and active:
            request = (2 - request[0], 1 - request[1])
        prices = PROFIT_SHIFT if regime == "objective" and active else PROFIT_BASE
        shipment = dispatch(self.stock, request)
        self.stock, immediate = outcome(shipment, request, demand, prices)
        self.period += 1
        self.profit += immediate
        done = self.period == PERIODS
        return self.read(regime, active), terminal(self.profit) if done else 0.0, done

    def close(self):
        pass
