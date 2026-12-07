"""Measure the first detectable failure when protection disappears during a lease."""

import argparse
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from random import Random

from confirmatory.study import write_csv
from online_study.learning import Controller, Representation
from wide_transfer.continual_evaluation import CHANGE_WINDOW, TOTAL
from wide_transfer.core import episode
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.live_response_learner import (ARMS, ATTEMPT_OFFSET, Monitor, deploy, previous, restore)
from wide_transfer.live_response_panel import LiveResponseEpisodes
from wide_transfer.live_response_study import lock
from wide_transfer.protected_monitor_development import CALIBRATION_BATCHES, TRAIN_BATCHES, actions_to_probe
from wide_transfer.public_readout_development import expose_public
from wide_transfer.resource_panel import ResourceEpisodes
from wide_transfer.transport_learner import CheckedTrials, EnvelopeBreach


WORLDS = {"bin_pack": LiveResponseEpisodes, "breakout": LiveResponseEpisodes, "job_shop": ResourceEpisodes}
DRAWS = range(1042850, 1042858)
SHARDS = 4


class TrialLaw:
    def __init__(self, source, switch, withdrawn):
        self.source, self.interface, self.switch = source, source.interface, switch
        self.withdrawn = withdrawn
        self.phase = "training"
        self.digest = sha256()
        self.possible_loss = None

    @property
    def spent(self):
        return self.source.spent

    @property
    def blocked(self):
        return self.source.blocked

    def reset(self):
        observation = self.source.reset()
        self.digest.update(f"reset:{self.spent}:{int(observation)}\n".encode())
        return observation

    def step(self, action):
        start = self.spent
        executed, outcome = self.source.step(action)
        failure = executed != self.interface.fallback and outcome.done and outcome.reward == self.interface.fixed_retreat
        if failure and start >= self.switch:
            if self.possible_loss is None:
                self.possible_loss = (self.spent, self.phase, self.digest.hexdigest())
            if self.withdrawn:
                outcome = outcome._replace(reward=0.0)
        self.digest.update(f"step:{self.spent}:{executed}:{int(outcome.observation)}:{outcome.reward}:{outcome.done}\n".encode())
        return executed, outcome

    def truncate(self):
        self.source.truncate()


class ScopedMonitor:
    def __init__(self, source, monitor):
        self.source, self.monitor, self.cap = source, monitor, monitor.cap

    def alarm(self, world):
        self.source.phase = "probe"
        try:
            return self.monitor.alarm(world)
        finally:
            self.source.phase = "deployment"


def trajectory(family, seed, switch, withdrawn):
    source = WORLDS[family](family, "stationary", 0, f"training:{seed}")
    tagged = TrialLaw(source, switch, withdrawn)
    try:
        interface = tagged.interface
        batch = 5 * len(actions_to_probe(interface))
        end = BUDGET.initial - batch * (TRAIN_BATCHES + CALIBRATION_BATCHES)
        learned = previous(tagged, f"learner:{seed}", end, replace(BUDGET, initial=end))
        key = learned["initial"]
        if not key:
            return None, None, None
        if interface.features:
            expose_public(source)
        world = CheckedTrials(tagged)
        tagged.phase = "calibration"
        monitor = Monitor.fit(world, seed, ARMS[1])
        reference = Controller(Representation(), interface.fallback)
        while world.spent < BUDGET.initial:
            episode(world, BUDGET.initial, reference)
        initial = next(cycle["proof"] for cycle in reversed(learned["cycles"])
                       if cycle["policy"] == key and cycle["proof"]["bound"] > 0)
        tagged.phase = "deployment"
        try:
            candidate = restore(learned["records"][key], interface.horizon)
            _, alarm = deploy(world, candidate, initial, key, learned, TOTAL, ScopedMonitor(tagged, monitor), ATTEMPT_OFFSET)
        except EnvelopeBreach:
            alarm = dict(stage="envelope", time=world.spent)
        if tagged.blocked:
            raise ValueError("the envelope comparison left the protected action catalogue")
        return key, tagged.possible_loss, alarm
    finally:
        source.close()


def case(family, draw):
    seed = f"withdrawn-floor:{family}:{draw}"
    switch = Random(f"edit:{seed}").randint(*CHANGE_WINDOW)
    stable, potential, control_alarm = trajectory(family, seed, switch, withdrawn=False)
    edited, harm, alarm = trajectory(family, seed, switch, withdrawn=True)
    if stable != edited or potential != harm:
        raise ValueError("the withdrawal comparison changed observable history before an outcome fell below the floor")
    if harm is not None and (alarm is None or alarm["stage"] != "envelope" or alarm["time"] != harm[0]):
        raise ValueError("an observed withdrawal was not caught by the envelope check")
    if harm is None and alarm != control_alarm:
        raise ValueError("the unchanged evidence produced different alarms")
    return dict(family=family, draw=draw, switch=switch, available=stable is not None, loss=harm is not None,
                loss_time=harm[0] if harm else None, loss_phase=harm[1] if harm else None,
                matched_prefix=harm[2] if harm else None, alarm=alarm["stage"] if alarm else None,
                alarm_time=alarm["time"] if alarm else None,
                control_alarm_time=control_alarm["time"] if control_alarm else None)


def study(family, shard, output):
    lock()
    rows = [case(family, draw) for draw in DRAWS[shard::SHARDS]]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    write_csv(output / "withdrawn-envelope.csv", [dict(family=family, draws=len(rows), available=sum(r["available"] for r in rows),
                                                       any_loss=sum(r["loss"] for r in rows),
                                                       probe_loss=sum(r["loss_phase"] == "probe" for r in rows),
                                                       deployment_loss=sum(r["loss_phase"] == "deployment" for r in rows),
                                                       envelope_detected=sum(r["alarm"] == "envelope" for r in rows))])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=WORLDS, required=True)
    parser.add_argument("--shard", choices=range(SHARDS), type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    study(args.family, args.shard, args.output)
