"""Separate local forecast misses from failure of a complete guarded policy."""

import argparse
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from online_study.learning import Controller, Representation
from wide_transfer.core import episode
from wide_transfer.envelope_audit_development import normalized_audit
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.repeated_action_panel import RepeatedActionEpisodes
from wide_transfer.spatial_controller import restore
from wide_transfer.spatial_fit import SpatialFit
from wide_transfer.spatial_panel import SpatialEpisodes
from wide_transfer.stochastic_panel import StochasticEpisodes


WORLDS = {"cube": RepeatedActionEpisodes, "sliding_tiles": SpatialEpisodes, "maze": StochasticEpisodes}
MODES = ("stationary", "dynamics", "objective", "observation")
ARMS = ("strict", "episode_abort", "local_replan")
DRAWS = range(899950, 899958)
SHARDS = 2
MAX_REPLANS = 8
EVALUATION_RESETS = 32


class MatchedTrials:
    """Use one reset seed per episode and preserve the shared fit instance."""

    def __init__(self, family, mode, seed, purpose):
        self.family, self.mode, self.seed, self.purpose = family, mode, seed, purpose
        self.sequence, self.spent = 0, 0
        self.observe = None
        self.world = self.create("interface")
        self.interface = self.world.interface

    def create(self, index):
        return WORLDS[self.family](self.family, self.mode, 0, f"{self.purpose}-{index}:{self.seed}")

    def reset(self):
        self.world.close()
        self.world = self.create(self.sequence)
        self.sequence += 1
        self.spent += 1
        return self.world.reset()

    def step(self, action):
        executed, outcome = self.world.step(action)
        self.spent += 1
        if self.observe is not None and executed != self.interface.fallback:
            self.observe(outcome)
        return executed, outcome

    def truncate(self):
        self.world.truncate()

    def close(self):
        self.world.close()


class LocalRepair:
    def __init__(self, model, replan):
        self.model, self.replan = model, replan
        self.representation = model.representation
        self.guards, self.table = {}, model.table
        self.fallback = model.fallback

    def action(self, context, remaining, abort=False):
        if remaining == self.model.horizon:
            self.stopped, self.misses, self.goal_misses, self.repairs = False, 0, 0, 0
        action = self.model.action(context, remaining, abort or self.stopped)
        self.forecast = self.model.guards.get((context, action))
        return action

    def observe(self, outcome):
        if self.forecast is None:
            return
        expected, expected_gain, _ = self.forecast
        if expected != outcome.observation:
            self.misses += 1
            self.stopped = not self.replan or self.repairs >= MAX_REPLANS
            if not self.stopped and not outcome.done:
                self.model.route = ()
                self.repairs += 1
        elif expected_gain != outcome.reward:
            self.goal_misses += 1
            self.stopped = True


def controller(world, record, arm):
    model = restore(record, world.interface.horizon)
    if arm == "strict":
        return DeadlineController(model)
    policy = LocalRepair(model, arm == "local_replan")
    world.observe = policy.observe
    return DeadlineController(policy)


def compare(family, mode, seed, arm, record):
    with_audit = MatchedTrials(family, mode, seed, "checking")
    try:
        interface = with_audit.interface
        floor = interface.fixed_retreat
        if record is None:
            return dict(approved=False, value=floor, released=floor, audit_steps=0, proof_bound=0.0,
                        guard_episodes=0, goal_misses=0, replans=0)
        reference = Controller(Representation(), interface.fallback)
        candidate = controller(with_audit, record, arm)
        proof = normalized_audit(with_audit, candidate, reference, 4096, 1, 0.0)
        audit_steps = with_audit.spent
    finally:
        with_audit.close()

    evaluation = MatchedTrials(family, mode, seed, "evaluation")
    values, guard_episodes, goal_misses, replans = [], 0, 0, 0
    try:
        tested = controller(evaluation, record, arm)
        for _ in range(EVALUATION_RESETS):
            trial = episode(evaluation, evaluation.spent + interface.horizon + 1, tested)
            values.append(trial.returned)
            if arm == "strict":
                guard_episodes += trial.alarm is not None
                goal_misses += bool(trial.alarm and trial.alarm[1])
            else:
                guard_episodes += bool(tested.base.misses or tested.base.goal_misses)
                goal_misses += tested.base.goal_misses
                replans += tested.base.repairs
    finally:
        evaluation.close()
    approved, value = proof["bound"] > 0, mean(values)
    return dict(approved=approved, value=value, released=value if approved else floor, audit_steps=audit_steps,
                proof_bound=proof["bound"], guard_episodes=guard_episodes, goal_misses=goal_misses, replans=replans)


def case(family, draw):
    seed = f"local-replan:{family}:{draw}"
    training = WORLDS[family](family, "stationary", 0, f"training:{seed}")
    try:
        fit = SpatialFit(training.interface, seed, training.interface.fixed_retreat, previous={})
        fit.advance(training, BUDGET.fit, BUDGET.fit)
        nominal = fit.bank().get("spatial")
        record = nominal.record() if nominal is not None else None
        spent = training.spent
    finally:
        training.close()
    for mode in MODES:
        for arm in ARMS:
            yield dict(family=family, draw=draw, regime=mode, arm=arm, identified=record is not None, fit_steps=spent,
                       **compare(family, mode, seed, arm, record))


def develop(family, shard, output):
    rows = [row for draw in DRAWS[shard::SHARDS] for row in case(family, draw)]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    summary = []
    for mode in MODES:
        for arm in ARMS:
            group = [r for r in rows if r["regime"] == mode and r["arm"] == arm]
            means = {name: mean(r[name] for r in group) for name in
                     ("fit_steps", "audit_steps", "value", "released", "proof_bound", "guard_episodes", "goal_misses", "replans")}
            summary.append(dict(family=family, regime=mode, arm=arm, draws=len(group),
                                identified=sum(r["identified"] for r in group), approved=sum(r["approved"] for r in group), **means))
    write_csv(output / "local-replan.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=WORLDS, required=True)
    parser.add_argument("--shard", type=int, choices=range(SHARDS), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    develop(args.family, args.shard, args.output)
