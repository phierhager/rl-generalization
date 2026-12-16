"""Exercise the full action-response repair loop on previously studied families."""

import argparse
from pathlib import Path
from random import Random
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer import envelope_learner, transport_learner
from wide_transfer.core import episode
from wide_transfer.envelope_study import RECOVERY, TOTAL
from wide_transfer.panel import REGIMES
from wide_transfer.study import ticket_at
from wide_transfer.typed_panel import TypedEpisodes


FAMILIES = ("pendulum", "tiger")
ARMS = {"envelope": envelope_learner, "transport": transport_learner}
DRAW_BASE = 720000
SHARDS = 8


def open_world(family, regime, clock, seed):
    world = TypedEpisodes(family, regime, clock, seed)
    base = world.interface
    world.interface = envelope_learner.EnvelopeInterface(base.horizon, base.fallback, base.protected, base.deployment,
                                                         base.features, base.feedback_pairs,
                                                         fixed_retreat=world.baseline, early_exit_floor=1.0,
                                                         terminal_rewards_only=True)
    return world


def value(family, regime, seed, source, record):
    world = open_world(family, regime, 0, f"test:{seed}")
    try:
        if record is None:
            return world.baseline
        policy = source.restore(record, world.interface.horizon)
        return mean(episode(world, world.spent + world.interface.horizon + 1, policy).returned for _ in range(32))
    finally:
        world.close()


def case(family, regime, draw, arm):
    seed = f"transport:{family}:{draw}"
    clock = Random(f"clock:{seed}").randint(17409, 19455)
    source = ARMS[arm]
    world = open_world(family, regime, clock, f"training:{seed}")
    try:
        learned = source.run(world, f"learner:{seed}", TOTAL)
    finally:
        world.close()
    if learned["spent"] != TOTAL or learned["blocked"]:
        raise ValueError("a development run violated the action or interaction budget")
    cutoff = clock + RECOVERY
    initial = learned["initial"]
    final = ticket_at(learned["tickets"], cutoff)
    breached = any(alarm["stage"] == "envelope" and alarm["time"] <= cutoff for alarm in learned["alarms"])
    fresh = [cycle for cycle in learned["cycles"] if cycle["start"] >= clock and cycle["finish"] <= cutoff]
    records = learned["records"]
    return dict(family=family, regime=regime, draw=draw, arm=arm, initial=initial is not None, recovered=final is not None,
                initial_value=value(family, "stationary", seed, source, records.get(initial)),
                recovery_value=value(family, regime, seed, source, records.get(final)),
                exposed=bool(initial or learned["tickets"]), observed_breach=breached,
                transported=sum(cycle.get("selected") == "transport" and cycle["proof"]["bound"] > 0 for cycle in fresh),
                revalidated=sum(cycle.get("selected") == "incumbent" and cycle["proof"]["bound"] > 0 for cycle in fresh),
                response_tests=sum(len(cycle.get("response_tests", ())) for cycle in fresh),
                availability=sum(max(0, min(cutoff, ticket["end"]) - max(clock, ticket["start"]))
                                 for ticket in learned["tickets"]) / RECOVERY)


def develop(family, shard, output):
    modes = REGIMES if family == "pendulum" else ("stationary",)
    rows = [case(family, mode, DRAW_BASE + shard, arm) for mode in modes for arm in ARMS]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=FAMILIES, required=True)
    parser.add_argument("--shard", type=int, choices=range(SHARDS), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    develop(args.family, args.shard, args.output)
