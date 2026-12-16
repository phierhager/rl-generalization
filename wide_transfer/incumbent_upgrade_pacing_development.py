"""Vary how often live certificates yield to protected policy improvement."""

import argparse
from functools import cache
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import archive_companion, archived_study, inventory_study, resource_study, stochastic_decisions
from wide_transfer.continual_evaluation import CHANGE_WINDOW, EARLY, MIDDLE, RECOVERY, TOTAL
from wide_transfer.study import exposures, ticket_at


STUDIES = {"cheetah": archived_study, "top_spin": archive_companion, "inventory_lost_sales": inventory_study,
           "job_shop": resource_study}
DRAWS = range(1052800, 1052808)
SMOKE_DRAW = 1052820
SHARDS = 4
REGISTERED = stochastic_decisions.IMPROVEMENT_LEASES
ARMS = {"registered": REGISTERED, "twice_interval": 2 * REGISTERED, "no_periodic_upgrade": TOTAL + 1}
RELEASE_MEASURES = ("initial_live", "early_live", "middle_live", "final_live", "random_live")
VALUE_MEASURES = ("initial_value", "early_value", "middle_value", "final_value", "random_value")


def overlap(entries, start, end, finish_field):
    return sum(max(0, min(end, item[finish_field]) - max(start, item["start"])) for item in entries)


def case(family, mode, draw):
    study = STUDIES[family]
    panel = study.PANEL
    seed = f"incumbent-upgrade-pacing:{family}:{draw}"
    switch = Random(f"change:{seed}").randint(*CHANGE_WINDOW)
    random_delay = Random(f"independent-clock:{seed}").randint(EARLY, RECOVERY)
    cutoff = switch + RECOVERY
    checkpoints = {"early": EARLY, "middle": MIDDLE, "final": RECOVERY, "random": random_delay}
    baseline = None
    for name, interval in ARMS.items():
        if name == "registered":
            learned, mixed = panel.learn(family, mode, seed, switch, True)
        else:
            # Each development case runs independently in one process. Restore the sealed schedule after it.
            with patch.object(stochastic_decisions, "IMPROVEMENT_LEASES", interval):
                learned, mixed = panel.learn(family, mode, seed, switch, True)
        tickets, cycles, records = (learned[field] for field in ("tickets", "cycles", "records"))
        initial = learned["initial"]
        common = tuple(c for c in cycles if c["finish"] <= stochastic_decisions.BUDGET.initial), initial
        if name == "registered":
            baseline = common
        elif common != baseline:
            raise ValueError("periodic upgrade pacing changed the initial fitted controller or its evidence")
        if learned["spent"] != TOTAL or learned["blocked"]:
            raise ValueError("a development arm exceeded its registered interaction or command limits")

        @cache
        def value(policy, regime):
            return panel.score(family, regime, seed, records.get(policy))["value"]

        live = {field: ticket_at(tickets, switch + delay) for field, delay in checkpoints.items()}
        approved = dict(initial_live=initial is not None, **{f"{field}_live": key is not None for field, key in live.items()})
        returns = dict(initial_value=value(initial, "stationary"),
                       **{f"{field}_value": value(key, mode) for field, key in live.items()})
        active = overlap(tickets, switch, cutoff, "end")
        upgrades = [cycle for cycle in cycles if cycle.get("upgrade")]
        upgrade_cost = overlap(upgrades, switch, cutoff, "finish")
        if not 0 <= active + upgrade_cost <= RECOVERY:
            raise ValueError("the visible deployment and proposal-fit time overlap")
        tests = exposures(tickets, initial, mode, switch, cutoff, mixed)
        envelope = any(alarm["stage"] == "envelope" and alarm["time"] <= cutoff for alarm in learned["alarms"])
        potentially_harmful = bool(tests and (envelope or any("deadline" not in records[key] for key, _, _ in tests)))
        successful_upgrades = sum(switch <= cycle["start"] <= cycle["finish"] <= cutoff and cycle["proof"]["bound"] > 0
                                  for cycle in upgrades)
        yield dict(family=family, regime=mode, draw=draw, arm=name, upgrade_interval=interval, switch=switch,
                   random_delay=random_delay, initial=initial or "", active_interactions=active,
                   upgrade_interactions=upgrade_cost, successful_upgrades=successful_upgrades,
                   exposed=bool(tests), envelope=envelope,
                   potentially_harmful=potentially_harmful, **approved, **returns)


def study(family, shard, output, smoke):
    protocol = STUDIES[family]
    protocol.lock()
    draws = (SMOKE_DRAW,) if smoke else DRAWS[shard::SHARDS]
    modes = protocol.regimes(family)
    rows = [row for draw, mode in product(draws, modes) for row in case(family, mode, draw)]
    summaries = []
    for mode, arm in product(modes, ARMS):
        group = [row for row in rows if (row["regime"], row["arm"]) == (mode, arm)]
        counts = (*RELEASE_MEASURES, "exposed", "envelope", "potentially_harmful")
        averages = (*VALUE_MEASURES, "active_interactions", "upgrade_interactions", "successful_upgrades")
        summaries.append(dict(family=family, regime=mode, arm=arm, draws=len(group),
                              **{field: sum(row[field] for row in group) for field in counts},
                              **{field: mean(row[field] for row in group) for field in averages}))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    write_csv(output / "incumbent-upgrade-pacing.csv", summaries)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=STUDIES, required=True)
    parser.add_argument("--shard", type=int, choices=range(SHARDS), default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    study(args.family, args.shard, args.output, args.smoke)
