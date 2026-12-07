"""Compare short and consequence-bearing protected probes at a hidden edit."""

import argparse
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from online_study.experiment import identifier
from online_study.learning import Controller, Representation
from wide_transfer.availability_rebind_development import FIT_LIMIT
from wide_transfer.availability_structure_development import WORLDS
from wide_transfer.certified_available_feedback import AvailableMemoryFit, restore
from wide_transfer.certified_feedback_study import lock as lock_feedback
from wide_transfer.core import episode
from wide_transfer.live_response_study import lock as lock_live
from wide_transfer.live_success_memory_development import with_memory
from wide_transfer.panel import REGIMES
from wide_transfer.protected_monitor_development import EDIT, LAUNCH, TIMELY, PublicFeatures, actions_to_probe
from wide_transfer.public_readout_development import expose_public
from wide_transfer.sequential_ranks import SequentialRanks
from wide_transfer.spatial_fit import ContextPulse
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.verify_available_feedback import verify_available_feedback
from wide_transfer.viability_discovery_development import public


DRAWS = range(1051200, 1051208)
SHARDS = 4
ARMS = ("short_pulse", "full_controller", "favorable_reset")
PRIOR = 2048
CALIBRATION = 4096
NEIGHBORS = 7
MINIMUM = 8
ALARM = 20


def local_rate(design, payoff, cost, queries):
    answer = []
    for query in queries:
        distance = np.square(design - query).sum(axis=1)
        neighbors = np.argsort(distance, kind="stable")[:NEIGHBORS]
        answer.append(float(payoff[neighbors].sum() / cost[neighbors].sum()))
    return np.asarray(answer)


class ResetSelection:
    def __init__(self, trials, floor):
        self.minimum = None
        if len(trials) < 4 * MINIMUM:
            return
        resets = [trial.observation for trial in trials]
        self.features = PublicFeatures(resets)
        self.design = self.features(resets)
        self.payoff = np.asarray([max(0.0, trial.returned - floor) for trial in trials])
        self.cost = np.asarray([len(trial.trace) + 1 for trial in trials])
        predictions = []
        for fold in (0, 1):
            observed, held_out = slice(1 - fold, None, 2), slice(fold, None, 2)
            estimate = local_rate(self.design[observed], self.payoff[observed], self.cost[observed], self.design[held_out])
            cutoff = float(np.median(estimate))
            kept = estimate > cutoff
            value, cost = self.payoff[held_out], self.cost[held_out]
            cost_with_retreats = cost[kept].sum() + 2 * (~kept).sum()
            if kept.sum() < MINIMUM or value[kept].sum() / cost_with_retreats <= value.sum() / cost.sum():
                return
            predictions.extend(estimate.tolist())
        self.minimum = float(np.median(predictions))

    @property
    def enabled(self):
        return self.minimum is not None

    def accepts(self, observation):
        return not self.enabled or local_rate(self.design, self.payoff, self.cost, self.features([observation]))[0] > self.minimum


class SelectiveController:
    def __init__(self, base, selection, fallback):
        self.base, self.selection, self.fallback = base, selection, fallback
        self.representation = self

    @property
    def guards(self):
        return self.base.guards if self.included else {}

    def start(self, observation):
        self.included = self.selection.accepts(observation)
        return self.base.representation.start(observation)

    def advance(self, context, action, observation):
        return self.base.representation.advance(context, action, observation)

    def action(self, context, remaining, abort=False):
        return self.base.action(context, remaining, abort) if self.included else self.fallback


def source_fit(make, family, seed):
    environment = make(family, "stationary", 0, f"training:{seed}")
    try:
        learned = with_memory(environment, f"learner:{seed}", FIT_LIMIT, AvailableMemoryFit, restore)
        if learned["spent"] != FIT_LIMIT or learned["blocked"]:
            raise ValueError("the common controller fit exceeded its protected limits")
        key = learned["initial"]
        return key, learned["records"].get(key)
    finally:
        environment.close()


def prior(make, family, seed, record):
    environment = public(make, family, "stationary", f"priority:{seed}")
    try:
        world = CheckedTrials(environment)
        horizon, fallback = world.interface.horizon, world.interface.fallback
        controller = restore(record, horizon) if record is not None else None
        trials = []
        while controller is not None and world.spent + horizon + 1 <= PRIOR:
            trials.append(episode(world, PRIOR, controller))
        cost = world.spent
        reference = Controller(Representation(), fallback)
        while world.spent < PRIOR:
            episode(world, PRIOR, reference)
        if environment.blocked or world.spent != PRIOR:
            raise ValueError("the prior exceeded its protected limits")
        return ResetSelection(trials, world.interface.fixed_retreat), cost
    finally:
        environment.close()


def trace(make, family, regime, switch, seed, record, selection, arm, budget, calibration=False, ranks=None):
    environment = make(family, regime, switch, seed)
    try:
        if environment.interface.features:
            expose_public(environment)
        world = CheckedTrials(environment)
        horizon, fallback = world.interface.horizon, world.interface.fallback
        actions = actions_to_probe(world.interface)
        generator = Random(f"probes:{seed}")
        controller = restore(record, horizon) if record is not None else None
        if arm == "favorable_reset" and controller is not None:
            controller = SelectiveController(controller, selection, fallback)
        cap = (min(horizon, 4) if arm == "short_pulse" else horizon) + 1
        maximum = budget // cap if calibration else budget
        scores, prefix, attempts, crossing, edit_in_probe = [], [], 0, None, False
        while world.spent + cap <= budget and attempts < maximum:
            if arm == "short_pulse":
                if not actions or horizon < 2:
                    break
                commands = generator.choices(actions, k=generator.randrange(1, min(horizon - 1, 3) + 1))
                controller = ContextPulse(commands, horizon, fallback)
            if controller is None:
                break
            trial = episode(world, budget, controller)
            attempts += 1
            edit_in_probe |= regime != "stationary" and trial.start < switch < world.spent
            accept = arm != "favorable_reset" or controller.included
            if world.spent <= switch:
                prefix.append((trial.start, world.spent, accept, trial.returned))
            if not accept:
                continue
            score = 1 - trial.returned
            scores.append(score)
            if ranks is not None and crossing is None and ranks.observe(score) >= ALARM:
                crossing = world.spent
        reference = Controller(Representation(), fallback)
        while world.spent < budget:
            episode(world, budget, reference)
        if environment.blocked or world.spent != budget:
            raise ValueError("the objective probes violated their protected limits")
        return scores, attempts, crossing, edit_in_probe, identifier(prefix)
    finally:
        environment.close()


def case(family, draw):
    make = WORLDS[family]
    seed = f"goal-probe:{family}:{draw}"
    switch = Random(f"change:{seed}").randint(*EDIT)
    fixed, record = source_fit(make, family, seed)
    selection, priority_cost = prior(make, family, seed, record)
    for arm in ARMS:
        basis, original_attempts, _, _, _ = trace(make, family, "stationary", 0, f"calibration:{seed}", record,
                                                  selection, arm, CALIBRATION, calibration=True)
        before_edit = None
        for regime in REGIMES:
            calibrated = len(basis) >= MINIMUM
            ranks = SequentialRanks(f"scores:{seed}", basis) if calibrated else None
            scores, attempts, alarm, crossed, prefix = trace(make, family, regime, switch, f"monitor:{seed}", record,
                                                               selection, arm, LAUNCH, ranks=ranks)
            if regime == "stationary":
                before_edit = prefix
            if prefix != before_edit:
                raise ValueError("a pure pre-edit probe disagreed with the matched stationary history")
            false_alarm = alarm is not None and (regime == "stationary" or alarm <= switch)
            true_alarm = alarm is not None and regime != "stationary" and alarm > switch
            yield dict(family=family, draw=draw, regime=regime, arm=arm, candidate=fixed or "",
                       gate=selection.enabled and arm == "favorable_reset", prefix=prefix,
                       prior_cost=priority_cost, calibration_attempts=original_attempts, calibration_scores=len(basis),
                       calibrated=calibrated, calibration_return=1 - mean(basis) if basis else None,
                       attempts=attempts, scores=len(scores), observed_return=1 - mean(scores) if scores else None,
                       crossed=crossed, false_alarm=false_alarm, early=true_alarm and alarm - switch <= TIMELY,
                       timely=true_alarm and alarm - switch <= 4 * TIMELY, delay=alarm-switch if true_alarm else None)


def study(family, shard, output):
    lock_live()
    lock_feedback()
    verify_available_feedback()
    rows = [row for draw in DRAWS[shard::SHARDS] for row in case(family, draw)]
    cells = []
    for mode, arm in product(REGIMES, ARMS):
        group = [row for row in rows if (row["regime"], row["arm"]) == (mode, arm)]
        counts = ("gate", "calibrated", "crossed", "false_alarm", "early", "timely")
        values = ("prior_cost", "calibration_attempts", "calibration_scores", "calibration_return", "attempts", "scores",
                  "observed_return", "delay")
        cells.append(dict(family=family, regime=mode, arm=arm, draws=len(group), candidates=sum(bool(r["candidate"]) for r in group),
                          **{key: sum(row[key] for row in group) for key in counts},
                          **{key: mean(observed) if (observed := [row[key] for row in group if row[key] is not None])
                             else None for key in values}))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    write_csv(output / "goal-probe.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=WORLDS, required=True)
    parser.add_argument("--shard", choices=range(SHARDS), type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    study(args.family, args.shard, args.output)
