"""Compare paid exploration under declared and independently enforced payoff floors."""

import argparse
from csv import DictReader
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean

from confirmatory.study import write_csv
from online_study.learning import Controller, Representation
from wide_transfer.continual_evaluation import CHANGE_WINDOW, TOTAL
from wide_transfer.core import episode
from wide_transfer.paid_outcome_review import DRAWS, STUDIES, PayoffObserver, regimes


GATES = ("registered", "declared_floor", "enforced_floor")
COUNTS = ("paid", "attempted_task", "incomplete", "losses", "early_losses")
FLAGS = ("released", "any_loss", "loss_before_release")
TIMES = ("first_release", "envelope_alarm", "first_loss")


def permits_exploration(interface, enforced_floor):
    """Use a verified floor for complete exploration episodes, including the deadline."""
    return (interface.can_preserve_retreat and enforced_floor is not None
            and enforced_floor >= interface.early_exit_floor)


def registered_outcomes(family, source):
    expected = set(product(DRAWS, regimes(family)))
    rows = {}
    for path in sorted(source.rglob("draws.csv")):
        with path.open(newline="") as stream:
            for row in DictReader(stream):
                identity = int(row["draw"]), row["regime"]
                if row["family"] != family or identity not in expected or identity in rows:
                    raise ValueError(f"unexpected or repeated payoff review identity {identity}")
                if any(row[key] not in ("True", "False") for key in FLAGS):
                    raise ValueError(f"invalid payoff review flags for {identity}")
                rows[identity] = dict(**{key: int(row[key]) for key in COUNTS},
                                      **{key: row[key] == "True" for key in FLAGS},
                                      **{key: int(row[key]) if row[key] else None for key in TIMES})
    if rows.keys() != expected:
        raise ValueError("the matched payoff review must be complete")
    return rows


def collect_retreat(environment):
    observer = PayoffObserver(environment)
    reference = Controller(Representation(), environment.interface.fallback)
    while environment.spent < TOTAL:
        episode(environment, TOTAL, reference)
    if environment.spent != TOTAL or environment.blocked or any(row.used_task_action for row in observer.paid):
        raise ValueError("the exploration gate exceeded the budget or left retreat")
    losses = [row.end for row in observer.paid if row.reward < observer.floor]
    return dict(paid=len(observer.paid), attempted_task=0, incomplete=observer.incomplete + observer.active,
                losses=len(losses), early_losses=len(losses), released=False, any_loss=bool(losses),
                loss_before_release=bool(losses), first_release=None, envelope_alarm=None,
                first_loss=min(losses, default=None))


def compare(family, draw, mode, registered):
    study = STUDIES[family]
    seed = f"paid-outcomes:{family}:{draw}"
    switch = Random(f"change:{seed}").randint(*CHANGE_WINDOW)
    withhold = None
    world = study.PANEL.construct(family, mode, switch, f"training:{seed}")
    try:
        declared = world.interface.early_exit_floor
        # In this experiment only Inventory has a payoff mapping that enforces the floor.
        # Both refusal laws lack independent enforcement, even when they declare a floor.
        enforced = declared if family == "inventory_lost_sales" else None
        permits = (True, permits_exploration(world.interface, declared), permits_exploration(world.interface, enforced))
        if not all(permits):
            withhold = collect_retreat(world)
    finally:
        world.close()
    # A gate that permits exploration passes control to the exact registered learner.
    for gate, allowed in zip(GATES, permits, strict=True):
        yield dict(family=family, draw=draw, regime=mode, gate=gate, withheld=not allowed,
                   **(registered if allowed else withhold))


def study(family, source, output):
    STUDIES[family].lock()
    baseline = registered_outcomes(family, source)
    rows = [row for (draw, mode), registered in sorted(baseline.items())
            for row in compare(family, draw, mode, registered)]
    cells = []
    for mode, gate in product(regimes(family), GATES):
        group = [row for row in rows if (row["regime"], row["gate"]) == (mode, gate)]
        first = [row["first_loss"] for row in group if row["first_loss"] is not None]
        cells.append(dict(family=family, regime=mode, gate=gate, draws=len(group),
                          **{key: sum(row[key] for row in group) for key in ("withheld", *COUNTS, *FLAGS)},
                          mean_first_loss=mean(first) if first else None))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    write_csv(output / "exploration-gate.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=STUDIES, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    study(args.family, args.input, args.output)
