"""Test whether an earlier observable change limits losses during probing or release."""

import argparse
from pathlib import Path
from random import Random

import numpy as np

from confirmatory.study import write_csv
from wide_transfer.certified_feedback_panel import FeedbackEpisodes
from wide_transfer.certified_feedback_study import lock as lock_feedback
from wide_transfer.certified_marker_memory import MarkerMemoryFit, restore
from wide_transfer.continual_evaluation import CHANGE_WINDOW, TOTAL
from wide_transfer.live_response_learner import ARMS as MONITORS, run
from wide_transfer.live_response_panel import LiveResponseEpisodes
from wide_transfer.live_response_study import lock as lock_live
from wide_transfer.live_success_memory_development import with_memory
from wide_transfer.public_readout_development import PublicVector
from wide_transfer.resource_panel import ResourceEpisodes
from wide_transfer.spatial_search import view
from wide_transfer.study import ticket_at
from wide_transfer.withdrawn_envelope_development import TrialLaw


WORLDS = {"space_invaders": FeedbackEpisodes, "breakout": LiveResponseEpisodes, "job_shop": ResourceEpisodes}
ARMS = ("stable", "withdrawal", "mask_only", "mask_then_withdrawal")
LEAD = 1024
DRAWS = range(1047300, 1047308)
SHARDS = 4


class PublicTape(TrialLaw):
    def __init__(self, source, change, loss, withdrawn):
        super().__init__(source, loss, withdrawn)
        self.change, self.before_change = change, None

    @property
    def task(self):
        return self.source.task

    def log_prefix(self):
        if self.before_change is None and self.spent >= self.change:
            self.before_change = self.digest.hexdigest()

    def readout(self, observation):
        values = observation.public if isinstance(observation, PublicVector) else view(observation)
        if values is not None:
            data = np.asarray(values).tobytes()
            self.digest.update(f"public:{len(data)}:".encode())
            self.digest.update(data)

    def reset(self):
        self.log_prefix()
        observation = super().reset()
        self.readout(observation)
        return observation

    def step(self, action):
        self.log_prefix()
        issued, outcome = super().step(action)
        self.readout(outcome.observation)
        return issued, outcome


def replay(family, seed, switch, arm):
    masked = arm in ("mask_only", "mask_then_withdrawal")
    withdrawn = arm in ("withdrawal", "mask_then_withdrawal")
    warning = switch - LEAD
    make = WORLDS[family]
    source = make(family, "observation" if masked else "stationary", warning, f"training:{seed}")
    tape = PublicTape(source, warning, switch, withdrawn)
    try:
        if make is FeedbackEpisodes:
            learned = with_memory(tape, f"learner:{seed}", TOTAL, MarkerMemoryFit, restore)
        else:
            learned = run(tape, f"learner:{seed}", TOTAL, MONITORS[1])
    finally:
        source.close()
    if learned["spent"] != TOTAL or learned["blocked"] or tape.before_change is None:
        raise ValueError("the paired traces violated their interaction or action limits")

    loss = tape.possible_loss[0] if withdrawn and tape.possible_loss is not None else None
    first = min((event for event in learned["alarms"] if warning < event["time"]),
                key=lambda event: event["time"], default=None)
    caught = loss is not None and any(event["time"] == loss and event["stage"] == "envelope"
                                      for event in learned["alarms"])
    row = dict(arm=arm, warning=warning, switch=switch, prefix=tape.before_change, initial=learned["initial"] is not None,
               active_at_warning=ticket_at(learned["tickets"], warning - 1) is not None,
               active_at_withdrawal=ticket_at(learned["tickets"], switch - 1) is not None,
               alarm=first["stage"] if first else None, alarm_time=first["time"] if first else None,
               alarm_before_withdrawal=first is not None and first["time"] < switch,
               loss=loss, envelope_alarm_at_loss=caught)
    return row, learned["initial"], tape.possible_loss, learned["alarms"]


def case(family, draw):
    seed = f"leading-evidence:{family}:{draw}"
    switch = Random(f"edit:{seed}").randint(*CHANGE_WINDOW)
    traces = {arm: replay(family, seed, switch, arm) for arm in ARMS}
    if len({(row["prefix"], key) for row, key, _, _ in traces.values()}) != 1:
        raise ValueError("the four regimes did not share the pre-edit evidence and initial controller")
    for control, changed in (("stable", "withdrawal"), ("mask_only", "mask_then_withdrawal")):
        _, _, potential, stable_alarms = traces[control]
        row, _, actual, observed_alarms = traces[changed]
        if potential != actual:
            raise ValueError("paired evidence diverged before protection could change a payout")
        if actual is None and stable_alarms != observed_alarms:
            raise ValueError("alarms differed on histories with the same outcomes")
        if (actual is not None) != row["envelope_alarm_at_loss"]:
            raise ValueError("the envelope monitor failed to log the first observed below-floor payout")
    for arm in ARMS:
        yield dict(family=family, draw=draw, **traces[arm][0])


def study(family, shard, output):
    lock_live()
    lock_feedback()
    rows = [row for draw in DRAWS[shard::SHARDS] for row in case(family, draw)]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    cells = []
    for arm in ARMS:
        part = [row for row in rows if row["arm"] == arm]
        cells.append(dict(family=family, arm=arm, draws=len(part), losses=sum(row["loss"] is not None for row in part),
                          **{key: sum(row[key] for row in part) for key in
                             ("initial", "active_at_warning", "active_at_withdrawal", "alarm_before_withdrawal",
                              "envelope_alarm_at_loss")}))
    write_csv(output / "leading-evidence.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=WORLDS, required=True)
    parser.add_argument("--shard", choices=range(SHARDS), type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    study(args.family, args.shard, args.output)
