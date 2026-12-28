"""Measure dispatch with temperature and reserve status reconstructed from actions."""

import argparse
from itertools import product
from pathlib import Path
from statistics import mean
from types import SimpleNamespace

from confirmatory.study import write_csv
from wide_transfer.certified_feedback_switch_study import WITNESS_DRAWS
from wide_transfer.completion_portfolio_microgrid import COMMANDS, FUEL, READY, DispatchWitness, Plant, process
from wide_transfer.completion_portfolio_panel import NativeEpisodes, lock
from wide_transfer.public_readout_development import expose_public
from wide_transfer.transport_learner import CheckedTrials


ARMS = ("full_state", "readout_only", "public_history", "public_upper_heat")
MODES = {"observation": "observation", "dynamics_shadow_mask": "dynamics"}


def replay(mode, arm, draw):
    law = MODES[mode]
    native = expose_public(NativeEpisodes("microgrid_dispatch", law, 0, f"completion-native-witness:microgrid_dispatch:{draw}"))
    try:
        world = CheckedTrials(native)
        proxy = SimpleNamespace()
        control = DispatchWitness(proxy, law)
        observation = world.reset()
        heat = .28 if arm == "public_upper_heat" else .21
        relay = READY
        heat_errors, relay_errors = [], []
        for _ in range(world.interface.horizon - 1):
            charge, _, _, fuel, load, wind, age = observation.public[:7]
            fuel = int(fuel)
            if arm == "full_state":
                estimated = native.task.plant
            elif arm == "readout_only":
                estimated = Plant(charge, .21, 0 if fuel < FUEL else READY, fuel)
            else:
                estimated = Plant(charge, heat, relay, fuel)
            actual = native.task.plant
            heat_errors.append(abs(estimated.heat - actual.heat))
            relay_errors.append(estimated.relay != actual.relay)
            proxy.plant, proxy.load, proxy.wind, proxy.elapsed = estimated, load, wind, int(age)
            action = control.action()
            prediction, _ = process(estimated, COMMANDS[action], load, wind, law)
            heat, relay = prediction.heat, prediction.relay
            _, outcome = world.step(action)
            observation = outcome.observation
            if outcome.done:
                break
        if not outcome.done or native.blocked:
            raise ValueError("the dispatch witness exceeded its registered command or horizon limits")
        return dict(family="microgrid_dispatch", regime=mode, arm=arm, draw=draw, value=outcome.reward,
                    spent=world.spent, heat_error=mean(heat_errors), final_heat_error=heat_errors[-1],
                    relay_errors=sum(relay_errors))
    finally:
        native.close()


def study(output):
    lock()
    rows = [replay(mode, arm, draw) for mode, arm, draw in product(MODES, ARMS, WITNESS_DRAWS)]
    cells = []
    for mode, arm in product(MODES, ARMS):
        selected = [row for row in rows if row["arm"] == arm and row["regime"] == mode]
        cells.append(dict(family="microgrid_dispatch", regime=mode, arm=arm, draws=len(selected),
                          success=sum(row["value"] == 1. for row in selected),
                          **{key: mean(r[key] for r in selected) for key in
                             ("value", "spent", "heat_error", "final_heat_error", "relay_errors")}))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    write_csv(output / "microgrid-public-information.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    study(parser.parse_args().output)
