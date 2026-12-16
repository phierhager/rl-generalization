"""Control for screening changes caused by adding replanning candidates."""

import argparse
from functools import partial
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer.continual_evaluation import CHANGE_WINDOW, RECOVERY, TOTAL
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.inverse_fit import InverseFit, InverseSpatial
from wide_transfer.inverse_spatial_search import InverseSearch
from wide_transfer.local_replan_development import WORLDS
from wide_transfer.replanning_cycle_development import assess
from wide_transfer.replanning_fit import ReplanningFit, uses_replanning
from wide_transfer.spatial_controller import SpatialController
from wide_transfer.stochastic_decisions import run
from wide_transfer.study import ticket_at
from wide_transfer.verify_replanning import verify_replanning


DRAWS = range(900180, 900186)
SHARDS = 3
REGIMES = ("stationary", "dynamics", "objective")
ADDITIONS = ("replan_spatial", "replan_archived")


class DuplicateFit(ReplanningFit):
    """Occupy each extra screening slot with the corresponding strict controller."""

    def __init__(self, interface, seed, baseline, previous, archives):
        super().__init__(interface, seed, baseline, previous, archives)
        self.strict_slots = {}

    def bank(self):
        candidates = super().bank()
        for name in ADDITIONS:
            proposal = candidates.get(name)
            if proposal is None:
                continue
            previous, strict = self.strict_slots.get(name, (None, None))
            if previous is not proposal:
                controller = InverseSpatial if isinstance(proposal.search, InverseSearch) else SpatialController
                strict = controller(proposal.search, proposal.horizon, proposal.fallback, proposal.floor, proposal.check_goal)
                self.strict_slots[name] = proposal, strict
            candidates[name] = strict
        return candidates


ARMS = {"original": InverseFit, "strict_slots": DuplicateFit, "replanning_slots": ReplanningFit}


def case(family, draw):
    constructor = WORLDS[family]
    seed = f"portfolio-interference:{family}:{draw}"
    switch = Random(f"change:{seed}").randint(*CHANGE_WINDOW)
    for mode, (arm, fit) in product(REGIMES, ARMS.items()):
        source = constructor(family, mode, switch, f"training:{seed}")
        try:
            factory = partial(fit, previous={}, archives={})
            learned = run(source, f"learner:{seed}", TOTAL, fit_factory=factory)
            if learned["spent"] != TOTAL or learned["blocked"]:
                raise ValueError("a portfolio comparison exceeded the shared interaction or action budget")
        finally:
            source.close()
        cutoff = BUDGET.initial if mode == "stationary" else switch + RECOVERY
        key = learned["initial"] if mode == "stationary" else ticket_at(learned["tickets"], cutoff)
        record = learned["records"].get(key)
        value, gain = assess(constructor, family, mode, seed, record)
        fitted = [cycle for cycle in learned["cycles"] if cycle["finish"] <= cutoff and "screen" in cycle]
        for cycle in fitted:
            for name in ADDITIONS:
                if name not in cycle["bank"]:
                    continue
                serialized = learned["records"][cycle["bank"][name]]
                if uses_replanning(serialized) != (arm == "replanning_slots"):
                    raise ValueError("the additional candidate had the wrong execution rule")
        selected = [cycle for cycle in fitted if cycle["selected"] in ADDITIONS]
        yield dict(family=family, draw=draw, regime=mode, arm=arm, switch=switch, value=value, gain=gain,
                   screens=sum(bool(cycle["screen"]) for cycle in fitted),
                   extra_offered=sum(name in cycle["bank"] for cycle, name in product(fitted, ADDITIONS)),
                   extra_trials=sum(len(cycle["screen"].get(name, ())) for cycle, name in product(fitted, ADDITIONS)),
                   total_trials=sum(len(values) for cycle in fitted for values in cycle["screen"].values()),
                   extra_selected=len(selected), extra_approved=sum(cycle["proof"]["bound"] > 0 for cycle in selected),
                   live=record is not None, replanning_live=uses_replanning(record))


def develop(family, shard, output):
    verify_replanning()
    rows = [row for draw in DRAWS[shard::SHARDS] for row in case(family, draw)]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    cells = []
    for mode, arm in product(REGIMES, ARMS):
        group = [row for row in rows if (row["regime"], row["arm"]) == (mode, arm)]
        cells.append(dict(family=family, regime=mode, arm=arm, draws=len(group), gain=mean(row["gain"] for row in group),
                          **{field: sum(row[field] for row in group) for field in
                             ("screens", "extra_offered", "extra_trials", "total_trials", "extra_selected", "extra_approved",
                              "live", "replanning_live")}))
    write_csv(output / "portfolio-interference.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=WORLDS, required=True)
    parser.add_argument("--shard", type=int, choices=range(SHARDS), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    develop(args.family, args.shard, args.output)
