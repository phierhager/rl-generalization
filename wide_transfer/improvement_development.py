"""Test the integrated adaptive learner in previously evaluated simulators."""

import argparse
from pathlib import Path
from random import Random

from confirmatory.study import write_csv
from wide_transfer import improvement_learner, transport_learner, transport_study
from wide_transfer.study import ticket_at
from wide_transfer.transport_panel import TransportEpisodes, regimes


FAMILIES = ("finger", "taxi", "cliff")
ARMS = ("transport", "protected_upgrades", "incumbent_upgrades")
DRAWS = range(810000, 810008)
SHARDS = 4


def case(family, regime, draw, arm):
    seed = f"improvement-development:{family}:{draw}"
    clock = Random(f"clock:{seed}").randint(17409, 19455)
    cutoff = clock + transport_study.RECOVERY
    world = TransportEpisodes(family, regime, clock, f"training:{seed}")
    try:
        if arm == "transport":
            learned = transport_learner.run(world, seed, transport_study.TOTAL)
        else:
            learned = improvement_learner.run(world, seed, transport_study.TOTAL, learn_incumbent=arm == "incumbent_upgrades")
    finally:
        world.close()
    if learned["spent"] != transport_study.TOTAL or learned["blocked"]:
        raise ValueError("a development run violated the action or interaction budget")
    initial = learned["initial"]
    final = ticket_at(learned["tickets"], cutoff)
    records = learned["records"]
    initial_mode = "stationary" if family != "cliff" else regime
    initial_value = transport_study.score(family, initial_mode, f"test:{seed}", records.get(initial))["value"]
    recovered_value = transport_study.score(family, regime, f"test:{seed}", records.get(final))["value"]
    active = sum(max(0, min(cutoff, lease["end"]) - max(clock, lease["start"]))
                 for lease in learned["tickets"]) / transport_study.RECOVERY
    upgrades = [cycle for cycle in learned["cycles"] if cycle.get("upgrade") and cycle["finish"] <= cutoff]
    breach = any(alarm["stage"] == "envelope" and alarm["time"] <= cutoff for alarm in learned["alarms"])
    return dict(family=family, regime=regime, draw=draw, arm=arm, initial=initial is not None, recovered=final is not None,
                initial_value=initial_value, recovered_value=recovered_value, active_clock=active,
                upgrades=len(upgrades), approved_upgrades=sum(cycle["proof"]["bound"] > 0 for cycle in upgrades),
                exposed=bool(initial or learned["tickets"]), observed_breach=breach)


def develop(family, shard, output):
    rows = [case(family, regime, draw, arm) for draw in DRAWS[shard::SHARDS] for regime in regimes(family) for arm in ARMS]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=FAMILIES, required=True)
    parser.add_argument("--shard", type=int, choices=range(SHARDS), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    develop(args.family, args.shard, args.output)
