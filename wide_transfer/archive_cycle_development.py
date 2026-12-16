"""Exercise retained effects through hidden sensor and dynamics edits."""

import argparse
from functools import partial
from pathlib import Path
from random import Random
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer.archived_fit import ArchivedFit
from wide_transfer.continual_evaluation import CHANGE_WINDOW, RECOVERY, TOTAL
from wide_transfer.core import episode
from wide_transfer.latent_board import latent, restore
from wide_transfer.repeated_action_panel import RepeatedActionEpisodes
from wide_transfer.spatial_panel import SpatialEpisodes
from wide_transfer.stochastic_decisions import run
from wide_transfer.stochastic_fit import StochasticFit
from wide_transfer.study import ticket_at


FAMILIES = ("cube", "sliding_tiles")
REGIMES = ("stationary", "observation", "dynamics")
DRAWS = range(899600, 899604)


def case(family, regime, draw, use_archive):
    seed = f"archive-renewal:{family}:{draw}"
    edit = Random(f"change:{seed}").randint(*CHANGE_WINDOW)
    constructor = RepeatedActionEpisodes if family == "cube" else SpatialEpisodes
    world = constructor(family, regime, edit, f"learning:{seed}")
    if use_archive:
        factory = partial(ArchivedFit, previous={}, archives={})
    else:
        factory = partial(StochasticFit, previous={}, require_fresh=True)
    try:
        fitted = run(world, f"learner:{seed}", TOTAL, fit_factory=factory)
        if fitted["spent"] != TOTAL or fitted["blocked"]:
            raise ValueError("a development run violated its interaction budget")
    finally:
        world.close()
    cutoff = edit + RECOVERY
    key = fitted["initial"] if regime == "stationary" else ticket_at(fitted["tickets"], cutoff)
    record = fitted["records"].get(key)
    checking = constructor(family, regime, 0, f"checking:{seed}")
    try:
        cap = checking.interface.horizon + 1
        if record is None:
            value = checking.interface.fixed_retreat
        else:
            controller = restore(record, checking.interface.horizon)
            value = mean(episode(checking, checking.spent + cap, controller).returned for _ in range(32))
    finally:
        checking.close()
    fresh = [cycle for cycle in fitted["cycles"] if "bank" in cycle and edit <= cycle["start"] <= cycle["finish"] <= cutoff]
    return dict(draw=draw, family=family, regime=regime, archive=use_archive, approved=record is not None, value=value,
                used_latent=latent(record), archived_proposal=any("archived_effects" in cycle["bank"] for cycle in fresh),
                archived_certificate=any(cycle["selected"] == "archived_effects" and cycle["proof"]["bound"] > 0 for cycle in fresh),
                active_at_edit=ticket_at(fitted["tickets"], edit) is not None,
                alarm=any(edit < event["time"] <= edit + 1024 for event in fitted["alarms"]))


def develop(family, shard, output):
    rows = [case(family, regime, DRAWS[shard], use_archive) for regime in REGIMES for use_archive in (False, True)]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "archive-cycle.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=FAMILIES, required=True)
    parser.add_argument("--shard", type=int, choices=range(len(DRAWS)), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    develop(args.family, args.shard, args.output)
