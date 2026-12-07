"""Measure whether experience with one hidden change helps or impairs the next recovery."""

import argparse
from functools import partial
from pathlib import Path
from random import Random
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer.continual_evaluation import CHANGE_WINDOW, EARLY, RECOVERY
from wide_transfer.core import episode
from wide_transfer.envelope_panel import EnvelopeEpisodes
from wide_transfer.inventory_study import lock, oracle_upper
from wide_transfer.replanning_fit import ReplanningFit, restore
from wide_transfer.stochastic_decisions import run
from wide_transfer.study import ticket_at
from wide_transfer.support_timing_development import INVENTORY, WORLDS as DISCLOSED
from wide_transfer.transport_learner import CheckedTrials


WORLDS = {**DISCLOSED, "ball_in_cup": EnvelopeEpisodes}
ORDERS = (("observation", "actions"), ("dynamics", "objective"))
ARMS = ("two_changes", "one_change")
DRAWS = range(999060, 999066)
SHARDS = 2
SECOND_WINDOW = (27649, 29695)
BUDGET = 38912
RESETS = 32


class ScheduledChanges:
    """Change only the native edit law at the charged interaction clock."""

    def __init__(self, environment, changes):
        self.environment, self.interface = environment, environment.interface
        self.changes = changes
        self.crossings = []
        self.start = None

    @property
    def spent(self):
        return self.environment.spent

    @property
    def blocked(self):
        return self.environment.blocked

    def update(self):
        for time, mode in self.changes:
            if self.spent >= time:
                self.environment.regime = mode
                self.environment.switch = time

    def reset(self):
        self.update()
        self.start = self.spent
        return self.environment.reset()

    def step(self, action):
        self.update()
        for time, _ in self.changes:
            if self.spent == time and self.start < time:
                self.crossings.append(time)
        return self.environment.step(action)

    def truncate(self):
        self.environment.truncate()


def score(make, family, mode, seed, policy):
    environment = make(family, mode, 0, f"scoring:{seed}")
    try:
        interface = environment.interface
        floor = interface.fixed_retreat
        if policy is None:
            return floor
        horizon = interface.horizon
        controller = restore(policy, horizon)
        world = CheckedTrials(environment)
        return mean(episode(world, world.spent + horizon + 1, controller).returned for _ in range(RESETS))
    finally:
        environment.close()


def case(family, draw, first_mode, second_mode):
    make = WORLDS[family]
    seed = f"serial-transfer:{family}:{draw}"
    first = Random(f"first-change:{seed}").randint(*CHANGE_WINDOW)
    second = Random(f"second-change:{seed}").randint(*SECOND_WINDOW)
    if not first + RECOVERY < second < BUDGET - RECOVERY:
        raise ValueError("registered scoring windows must fit between the changes")
    for arm in ARMS:
        environment = make(family, "stationary", 0, f"training:{seed}")
        try:
            events = ((first, first_mode), (second, second_mode)) if arm == "two_changes" else ((second, second_mode),)
            world = ScheduledChanges(environment, events)
            learned = run(world, f"learner:{seed}", BUDGET, fit_factory=partial(ReplanningFit, previous={}, archives={}))
            if learned["spent"] != BUDGET or learned["blocked"]:
                raise ValueError("the serial-change learner left the shared interaction budget")
            floor = world.interface.fixed_retreat
        finally:
            environment.close()
        for ordinal, switch, mode in ((1, first, first_mode if arm == "two_changes" else "stationary"),
                                      (2, second, second_mode)):
            cutoff = switch + RECOVERY
            identity = ticket_at(learned["tickets"], cutoff)
            policy = learned["records"].get(identity)
            before = ticket_at(learned["tickets"], switch)
            alarms = [a for a in learned["alarms"] if switch <= a["time"] <= cutoff]
            fresh = [cycle for cycle in learned["cycles"] if switch <= cycle["start"] <= cycle["finish"] <= cutoff
                     and cycle["proof"]["bound"] > 0]
            view = score(make, family, mode, seed, policy)
            upper = oracle_upper(family, mode, draw) if family == INVENTORY else 1.0
            yield dict(family=family, draw=draw, order=f"{first_mode}_then_{second_mode}", arm=arm, window=ordinal,
                       regime=mode, switch=switch, mid_episode=switch in world.crossings,
                       live_at_switch=before is not None, detected_early=any(a["time"] <= switch + EARLY for a in alarms),
                       first_alarm=min((a["time"] - switch for a in alarms), default=None),
                       fresh_certificate=bool(fresh), live_at_checkpoint=policy is not None,
                       envelope_alarms=sum(a["stage"] == "envelope" for a in alarms),
                       oracle_fraction=(view - floor) / (upper - floor), value=view)


def study(family, shard, output):
    lock()
    rows = [row for draw in DRAWS[shard::SHARDS] for sequence in ORDERS for row in case(family, draw, *sequence)]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    cells = []
    for first, second in ORDERS:
        order = f"{first}_then_{second}"
        for arm in ARMS:
            for window in (1, 2):
                group = [row for row in rows if (row["order"], row["arm"], row["window"]) == (order, arm, window)]
                cells.append(dict(family=family, order=order, arm=arm, window=window, draws=len(group),
                                  oracle_fraction=mean(r["oracle_fraction"] for r in group), value=mean(r["value"] for r in group),
                                  **{field: sum(row[field] for row in group) for field in
                                     ("mid_episode", "live_at_switch", "detected_early", "fresh_certificate",
                                      "live_at_checkpoint", "envelope_alarms")}))
    write_csv(output / "serial-changes.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=WORLDS, required=True)
    parser.add_argument("--shard", type=int, choices=range(SHARDS), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    study(args.family, args.shard, args.output)
