"""Exercise stochastic proposals and live evidence repair in the complete decision loop."""

import argparse
from functools import partial
from pathlib import Path
from random import Random
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer.continual_evaluation import CHANGE_WINDOW, RECOVERY, TOTAL
from wide_transfer.core import episode
from wide_transfer.repeated_action_panel import RepeatedActionEpisodes
from wide_transfer.spatial_fit import SpatialFit
from wide_transfer.stochastic_controller import restore, stochastic
from wide_transfer.stochastic_decisions import run as response_renewal
from wide_transfer.stochastic_fit import StochasticFit
from wide_transfer.structured_decisions import run as original_renewal
from wide_transfer.study import ticket_at


REGIMES = ("stationary", "dynamics", "objective", "actions")
ARMS = ("spatial", "stochastic_bank", "stochastic_renewal")
DRAWS = range(899200, 899204)


def case(regime, draw, arm):
    seed = f"stochastic-renewal-development:{draw}"
    switch = Random(f"change:{seed}").randint(*CHANGE_WINDOW)
    world = RepeatedActionEpisodes("cube", regime, switch, f"training:{seed}")
    try:
        fit = SpatialFit if arm == "spatial" else StochasticFit
        process = response_renewal if arm == "stochastic_renewal" else original_renewal
        factory = (partial(fit, previous={}, require_fresh=True) if arm == "stochastic_renewal" else partial(fit, previous={}))
        learned = process(world, f"agent:{seed}", TOTAL, fit_factory=factory)
        if learned["spent"] != TOTAL or learned["blocked"]:
            raise ValueError("a development run violated its interaction budget")
    finally:
        world.close()
    cutoff = switch + RECOVERY
    key = learned["initial"] if regime == "stationary" else ticket_at(learned["tickets"], cutoff)
    record = learned["records"].get(key)
    evaluation = RepeatedActionEpisodes("cube", regime, 0, f"evaluation:{seed}")
    try:
        horizon = evaluation.interface.horizon
        if record is None:
            value = evaluation.interface.fixed_retreat
        else:
            controller = restore(record, horizon)
            value = mean(episode(evaluation, evaluation.spent + horizon + 1, controller).returned for _ in range(32))
    finally:
        evaluation.close()
    fresh = [cycle for cycle in learned["cycles"] if cycle.get("bank") and cycle["start"] >= switch and cycle["finish"] <= cutoff]
    events = [event for event in learned["alarms"] if switch < event["time"] <= cutoff]
    return dict(draw=draw, regime=regime, arm=arm, approved=record is not None, responses=stochastic(record), value=value,
                response_alarm=any(event["stage"] == "response_frequency" for event in events),
                guard_alarm=any(event["stage"] == "guard" for event in events),
                new_response=any("response_set" in cycle["bank"] for cycle in fresh),
                remap_proposed=any("response_rekey" in cycle["bank"] for cycle in fresh),
                remap_released=any(cycle["selected"] == "response_rekey" and cycle["proof"]["bound"] > 0 for cycle in fresh))


def develop(shard, output):
    output.mkdir(parents=True, exist_ok=True)
    rows = [case(regime, DRAWS[shard], arm) for regime in REGIMES for arm in ARMS]
    write_csv(output / "stochastic-cycle.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard", type=int, choices=range(len(DRAWS)), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    develop(args.shard, args.output)
