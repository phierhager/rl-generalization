"""Compare portfolio decisions with and without stochastic proposals on the same budget."""

import argparse
from functools import partial
from pathlib import Path
from random import Random
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer.continual_evaluation import CHANGE_WINDOW, RECOVERY, TOTAL
from wide_transfer.core import episode
from wide_transfer.repair_window_development import environment as known_environment
from wide_transfer.repeated_action_panel import RepeatedActionEpisodes
from wide_transfer.spatial_fit import SpatialFit
from wide_transfer.stochastic_controller import restore, stochastic
from wide_transfer.stochastic_fit import StochasticFit
from wide_transfer.structured_decisions import run
from wide_transfer.structured_panel import StructuredEpisodes
from wide_transfer.study import ticket_at


MODES = {"cube": ("stationary", "dynamics", "actions"), "freeway": ("stationary", "actions"),
         "babyai": ("stationary", "dynamics")}
DRAWS = range(899100, 899104)


def create(family, regime, switch, source):
    constructor = {"cube": RepeatedActionEpisodes, "freeway": StructuredEpisodes, "babyai": known_environment}[family]
    return constructor(family, regime, switch, source)


def case(family, mode, draw, learner):
    seed = f"checked-stochastic-portfolio:{family}:{draw}"
    switch = Random(f"change:{seed}").randint(*CHANGE_WINDOW)
    world = create(family, mode, switch, f"training:{seed}")
    try:
        fitted = run(world, f"portfolio:{seed}", TOTAL, fit_factory=partial(learner, previous={}))
        if fitted["spent"] != TOTAL or fitted["blocked"]:
            raise ValueError("a development run violated its interaction budget")
        key = fitted["initial"] if mode == "stationary" else ticket_at(fitted["tickets"], switch + RECOVERY)
        record = fitted["records"].get(key)
    finally:
        world.close()
    evaluation = create(family, mode, 0, f"evaluation:{seed}")
    try:
        horizon = evaluation.interface.horizon
        if record is None:
            value = evaluation.interface.fixed_retreat
        else:
            controller = restore(record, horizon)
            value = mean(episode(evaluation, evaluation.spent + horizon + 1, controller).returned for _ in range(32))
    finally:
        evaluation.close()
    return dict(family=family, regime=mode, draw=draw, responses=learner is StochasticFit, approved=record is not None,
                value=value, used_responses=stochastic(record),
                proposed_responses=any("response_set" in cycle.get("bank", {}) and cycle["finish"] <= switch + RECOVERY
                                       for cycle in fitted["cycles"]),
                guard_alarm=any(event["stage"] == "guard" and switch < event["time"] <= switch + RECOVERY
                                for event in fitted["alarms"]))


def develop(family, shard, output):
    rows = [case(family, regime, DRAWS[shard], learner) for regime in MODES[family] for learner in (SpatialFit, StochasticFit)]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "stochastic-integration.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=MODES, required=True)
    parser.add_argument("--shard", type=int, choices=range(len(DRAWS)), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    develop(args.family, args.shard, args.output)
