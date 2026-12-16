"""Audit realized losses before and after the first release without changing the learner."""

import argparse
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import archived_study, inventory_study, live_response_study, replanning_study
from wide_transfer.continual_evaluation import CHANGE_WINDOW, TOTAL


STUDIES = {"tetris": archived_study, "breakout_unprotected": live_response_study,
           "lander_unprotected": replanning_study, "inventory_lost_sales": inventory_study}
DRAWS = range(1052900, 1052904)
SMOKE_DRAW = 1052920
SHARDS = 2


@dataclass(frozen=True)
class PaidEpisode:
    end: int
    reward: float
    used_task_action: bool


class PayoffObserver:
    def __init__(self, environment):
        self.environment = environment
        self.floor = environment.interface.fixed_retreat
        self.fallback = environment.interface.fallback
        if self.floor is None:
            raise ValueError("the payoff review requires a fixed reference payout")
        self.paid = []
        self.incomplete = 0
        self.returned = 0.0
        self.active = self.used_task_action = False
        self.original_reset = environment.reset
        self.original_step = environment.step
        environment.reset = self.reset
        environment.step = self.step

    def reset(self):
        self.incomplete += self.active
        observation = self.original_reset()
        self.active, self.used_task_action = True, False
        self.returned = 0.0
        return observation

    def step(self, action):
        executed, outcome = self.original_step(action)
        self.used_task_action |= executed != self.fallback
        self.returned += float(outcome.reward)
        if outcome.done:
            self.paid.append(PaidEpisode(self.environment.spent, self.returned, self.used_task_action))
            self.active = False
        return executed, outcome


def regimes(family):
    return ("stationary", "dynamics") if family == "inventory_lost_sales" else STUDIES[family].regimes(family)


def case(family, mode, draw):
    panel = STUDIES[family].PANEL
    seed = f"paid-outcomes:{family}:{draw}"
    switch = Random(f"change:{seed}").randint(*CHANGE_WINDOW)
    constructor, observers = panel.construct, []

    def observe(*args):
        environment = constructor(*args)
        observers.append(PayoffObserver(environment))
        return environment

    reference, mixed = panel.learn(family, mode, seed, switch, True)
    with patch.object(panel, "construct", observe):
        learned, observed_mixed = panel.learn(family, mode, seed, switch, True)
    if len(observers) != 1 or learned != reference or observed_mixed != mixed:
        raise ValueError("payoff observation changed the learner trace")
    if learned["spent"] != TOTAL or learned["blocked"]:
        raise ValueError("the observed learner violated its registered limits")

    ledger = observers[0]
    if any(episode.reward != ledger.floor for episode in ledger.paid if not episode.used_task_action):
        raise ValueError("the observed retreat payouts did not match the fixed reference")
    first_release = min((ticket["start"] for ticket in learned["tickets"] if ticket["end"] > ticket["start"]), default=None)
    losses = [episode for episode in ledger.paid if episode.reward < ledger.floor]
    early = [episode for episode in losses if first_release is None or episode.end <= first_release]
    scheduled = min((event["time"] for event in learned["alarms"] if event["stage"] == "envelope"), default=None)
    return dict(family=family, regime=mode, draw=draw, released=first_release is not None, first_release=first_release,
                paid=len(ledger.paid), attempted_task=sum(episode.used_task_action for episode in ledger.paid),
                incomplete=ledger.incomplete + ledger.active, any_loss=bool(losses), losses=len(losses),
                loss_before_release=bool(early), early_losses=len(early),
                first_loss=losses[0].end if losses else None,
                minimum_payout=min((episode.reward for episode in losses), default=None),
                envelope_alarm=scheduled)


def study(family, shard, output, smoke):
    STUDIES[family].lock()
    draws = (SMOKE_DRAW,) if smoke else DRAWS[shard::SHARDS]
    rows = [case(family, mode, draw) for draw, mode in product(draws, regimes(family))]
    cells = []
    for mode in regimes(family):
        group = [row for row in rows if row["regime"] == mode]
        times = [row["first_loss"] for row in group if row["first_loss"] is not None]
        cells.append(dict(family=family, regime=mode, draws=len(group),
                          **{key: sum(row[key] for row in group) for key in
                             ("released", "paid", "attempted_task", "incomplete", "any_loss", "losses",
                              "loss_before_release", "early_losses")},
                          mean_first_loss=mean(times) if times else None))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    write_csv(output / "paid-outcome-review.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=STUDIES, required=True)
    parser.add_argument("--shard", type=int, choices=range(SHARDS), default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    study(args.family, args.shard, args.output, args.smoke)
