"""Recover concealed tank inflows from a known intervention and public levels."""

import argparse
from pathlib import Path
from statistics import mean
from types import SimpleNamespace

from confirmatory.study import write_csv
from wide_transfer.certified_feedback_switch_study import WITNESS_DRAWS
from wide_transfer.public_readout_development import expose_public
from wide_transfer.temporal_portfolio_panel import NativeEpisodes, lock
from wide_transfer.temporal_portfolio_tanks import COMMANDS, NOMINAL, TankWitness, evolution, steady
from wide_transfer.transport_learner import CheckedTrials


FAMILY = "quadruple_tank"
REGIME = "observation"
ARMS = ("snapshot", "history")
EQUILIBRIUM = steady(NOMINAL)


def levels(observation):
    return tuple(float(level) for level in observation.public[:2])


def infer_upper(before, after, pumps):
    initial = list(EQUILIBRIUM[2:])
    for channel, center in enumerate(EQUILIBRIUM[2:]):
        low, high = .55 * center, 1.45 * center
        for _ in range(42):
            midpoint = (low + high) / 2
            initial[channel] = midpoint
            lower = evolution((*before, *initial), pumps)[channel]
            if lower < after[channel]:
                low = midpoint
            else:
                high = midpoint
        initial[channel] = (low + high) / 2
    return evolution((*before, *initial), pumps)[2:]


def replay(draw, arm):
    seed = f"temporal-native-witness:{FAMILY}:{draw}"
    native = expose_public(NativeEpisodes(FAMILY, REGIME, 0, seed))
    try:
        world = CheckedTrials(native)
        measured = levels(world.reset())
        upper = EQUILIBRIUM[2:]
        policy = TankWitness(SimpleNamespace(levels=None), REGIME)
        error = 0.
        predicted_error = 0.
        for decision in range(world.interface.horizon - 1):
            policy.task.levels = (*measured, *upper)
            action = policy.action()
            pumps = COMMANDS[action]
            predicted = evolution(policy.task.levels, pumps)
            _, outcome = world.step(action)
            following = levels(outcome.observation)
            if decision > 0:
                predicted_error = max(predicted_error, *(abs(a - b) for a, b in zip(predicted[:2], following, strict=True)))
            if outcome.done:
                break
            if arm == "history":
                upper = infer_upper(measured, following, pumps) if decision == 0 else predicted[2:]
            current = native.task.levels[2:]
            error = max(error, *(abs(a - b) for a, b in zip(upper, current, strict=True)))
            measured = following
        if native.blocked or not outcome.done or not world.interface.fixed_retreat <= outcome.reward <= 1.:
            raise ValueError("the public controller left the protected interface")
        if arm == "history" and max(error, predicted_error) > 1e-10:
            raise ValueError("the public history failed to recover the hidden inflows")
        return outcome.reward, decision + 1, error, predicted_error
    finally:
        native.close()


def study(output):
    seal = lock()
    rows = []
    for draw in WITNESS_DRAWS:
        for arm in ARMS:
            value, decisions, hidden_error, next_readout_error = replay(draw, arm)
            rows.append(dict(family=FAMILY, regime=REGIME, draw=draw, arm=arm, value=value, decisions=decisions,
                             hidden_error=hidden_error, next_readout_error=next_readout_error, lock=seal))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    cells = []
    for arm in ARMS:
        group = [row for row in rows if row["arm"] == arm]
        cells.append(dict(family=FAMILY, regime=REGIME, arm=arm, draws=len(group), lock=seal,
                          **{name: mean(row[name] for row in group) for name in ("value", "decisions")},
                          **{name: max(row[name] for row in group) for name in ("hidden_error", "next_readout_error")}))
    write_csv(output / "public-reconstruction.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    study(**vars(parser.parse_args()))
