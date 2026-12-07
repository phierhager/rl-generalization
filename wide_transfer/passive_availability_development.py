"""Compare availability checks made without dividing the exploration budget."""

import argparse
from functools import cache
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer import available_feedback_study, knapsack_available_study, live_response_study
from wide_transfer.certified_available_feedback import AvailableMemoryFit, restore, uses_availability
from wide_transfer.certified_marker_memory import MarkerMemoryFit
from wide_transfer.continual_evaluation import CHANGE_WINDOW, EARLY, RECOVERY, TOTAL
from wide_transfer.core import episode
from wide_transfer.live_response_evaluation import ASSESSMENT_RESETS
from wide_transfer.live_success_memory_development import with_memory
from wide_transfer.paid_outcome_review import PayoffObserver
from wide_transfer.passive_availability import PassiveAvailabilityFit
from wide_transfer.study import ticket_at
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.viability_discovery_development import public


STUDIES = {"bipedal_walker": available_feedback_study, "knapsack": knapsack_available_study, "breakout": live_response_study}
ARMS = {"base": MarkerMemoryFit, "budget_boundaries": AvailableMemoryFit, "episode_boundaries": PassiveAvailabilityFit}
REGIMES = ("stationary", "dynamics", "actions")
DRAWS = range(1054900, 1054908)
SHARDS = 4
FLAGS = ("matched", "live_model", "unchanged", "initial_live", "recovery_live", "clock_live", "paid_loss")
SCORES = ("initial_value", "recovery_value", "clock_value")


def assessed(panel, family, mode, seed, record):
    if record is None:
        return panel.families[family].baseline
    environment = public(panel.construct, family, mode, f"assessment:{seed}")
    try:
        world = CheckedTrials(environment)
        policy = restore(record, world.interface.horizon)
        cap = world.interface.horizon + 1
        outcomes = [episode(world, world.spent + cap, policy).returned for _ in range(ASSESSMENT_RESETS)]
        if environment.blocked:
            raise ValueError("an independently assessed controller left the registered command catalogue")
        return mean(outcomes)
    finally:
        environment.close()


def compare(family, mode, draw):
    panel = STUDIES[family].PANEL
    seed = f"passive-availability:{family}:{draw}"
    edit = Random(f"change:{seed}").randint(*CHANGE_WINDOW)
    cutoff = edit + RECOVERY
    clock = edit + Random(f"independent-clock:{seed}").randint(EARLY, RECOVERY)
    original = None

    for arm, fit_type in ARMS.items():
        environment = panel.construct(family, mode, edit, f"training:{seed}")
        fits = []

        def tracked_fit(*args, **kwargs):
            fitted = fit_type(*args, **kwargs)
            fits.append(fitted)
            return fitted

        try:
            observer = PayoffObserver(environment)
            learned = with_memory(environment, f"learner:{seed}", TOTAL, tracked_fit, restore)
            if learned["spent"] != TOTAL or learned["blocked"]:
                raise ValueError("a matched learner left the registered interaction or action budget")
        finally:
            environment.close()

        matches = [fit.routed for fit in fits if getattr(fit, "routed", None) is not None]
        matched = bool(matches) if arm == "budget_boundaries" else any(model.accepted_at is not None for model in matches)
        history = learned, tuple(observer.paid)
        if original is None:
            original = history
        unchanged = history == original
        if arm == "episode_boundaries" and not matched and not unchanged:
            raise ValueError("episode-boundary evidence checks changed an execution with no accepted model")

        initial = learned["initial"]
        recovery, nearby = (ticket_at(learned["tickets"], time) for time in (cutoff, clock))
        records = learned["records"]

        @cache
        def value(current_mode, key):
            return assessed(panel, family, current_mode, seed, records.get(key))

        yield dict(family=family, regime=mode, draw=draw, arm=arm, matched=matched, unchanged=unchanged,
                   live_model=uses_availability(records.get(recovery)), initial_live=initial is not None,
                   recovery_live=recovery is not None, clock_live=nearby is not None,
                   paid_loss=any(outcome.reward < observer.floor for outcome in observer.paid),
                   initial_value=value("stationary", initial), recovery_value=value(mode, recovery), clock_value=value(mode, nearby))


def study(family, shard, output):
    STUDIES[family].lock()
    rows = [row for draw, mode in product(DRAWS[shard::SHARDS], REGIMES) for row in compare(family, mode, draw)]
    cells = []
    for mode, arm in product(REGIMES, ARMS):
        group = [row for row in rows if row["regime"] == mode and row["arm"] == arm]
        cells.append(dict(family=family, regime=mode, arm=arm, draws=len(group),
                          **{field: sum(r[field] for r in group) for field in FLAGS},
                          **{field: mean(r[field] for r in group) for field in SCORES}))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    write_csv(output / "passive-availability.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=STUDIES, required=True)
    parser.add_argument("--shard", type=int, choices=range(SHARDS), required=True)
    parser.add_argument("--output", type=Path, required=True)
    study(**vars(parser.parse_args()))
