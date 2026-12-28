"""Verify the finite inventory port against the pinned upstream event logic."""

import argparse
import sys
from hashlib import sha1
from pathlib import Path
from random import Random
from types import ModuleType

import numpy as np

from wide_transfer.native_inventory import CONTROLS, PERIODS, PROFIT_BASE, PROFIT_SHIFT, START, dispatch, outcome


def checked_source(root, name, digest):
    raw = (root / name).read_bytes()
    blob = f"blob {len(raw)}\0".encode() + raw
    if sha1(blob).hexdigest() != digest:
        raise ValueError(f"unexpected OR-Gym source: {name}")
    return raw.decode()


def native_type(root):
    import gymnasium

    utilities = checked_source(root, "or_gym/utils.py", "c98eff064bb0e031d0fb26e30fa1a706b6700fa0")
    source = checked_source(root, "or_gym/envs/supply_chain/inventory_management.py", "7fe3d4061bf7a9a7d36de83b62ae3eab93d4c9b5")
    sys.modules["gym"] = gymnasium
    sys.modules["or_gym"] = ModuleType("or_gym")
    module = ModuleType("or_gym.utils")
    exec(utilities, module.__dict__)
    sys.modules["or_gym.utils"] = module
    native = {}
    exec(source.replace("np.Inf", "np.inf"), native)
    return native["InvManagementLostSalesEnv"]


def compare(root):
    factory = native_type(root)
    rng = Random(76041)
    compared = 0
    for prices in (PROFIT_BASE, PROFIT_SHIFT):
        price, raw_cost, demand_cost, order_cost, shop_holding, warehouse_holding = prices
        for _ in range(64):
            demands = rng.choices(range(3), k=PERIODS)
            orders = rng.choices(CONTROLS, k=PERIODS)
            env = factory(periods=PERIODS, I0=list(START[:2]), p=price, r=[5, 3, raw_cost], k=[demand_cost, order_cost, 0],
                          h=[shop_holding, warehouse_holding], c=[2, 1], L=[2, 3], dist=5, user_D=demands, alpha=1.0)
            stock = START
            for period, (order, demand) in enumerate(zip(orders, demands, strict=True), 1):
                _, upstream_profit, ended, _ = env.step(np.asarray(order))
                stock, profit = outcome(dispatch(stock, order), order, demand, prices)
                actual = (tuple(env.I[period]), tuple(env.T[period]), upstream_profit, ended)
                port = (stock[:2], (sum(stock.shop_queue), sum(stock.warehouse_queue)), profit, period == PERIODS)
                if actual != port:
                    raise ValueError(f"native inventory transition differed at period {period}")
                compared += 1
    return compared


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    print(f"{compare(parser.parse_args().upstream)} pinned native inventory transitions matched")
