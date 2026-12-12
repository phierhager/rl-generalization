"""Compare short target tracking with data-fitted long-horizon stabilization."""

import argparse
from pathlib import Path
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from wide_transfer.core import select
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.goal_free_exploration_development import (PulseEffects, TargetFeedback, protected_prefix, probe_targets)
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.public_readout_development import assess, expose_public
from wide_transfer.replanning_fit import ReplanningFit
from wide_transfer.structured_decisions import build_bank
from wide_transfer.temporal_transfer_development import probe_digest
from wide_transfer.terminal_targets_development import terminal_targets
from wide_transfer.termination_proxy_development import LANDER, WORLDS
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.verify_replanning import verify_replanning


FAMILIES = (LANDER, "ball_in_cup", "reacher", "inventory_lost_sales")
REGIMES = ("stationary", "observation", "dynamics")
ARMS = ("ordinary", "short_tracking", "long_stabilizing")
DRAWS = range(900780, 900788)
SHARDS = 4
HORIZON = 20


class StabilizingEffects:
    def __init__(self, dynamics):
        self.dynamics, self.actions = dynamics, dynamics.actions
        effects = dynamics.change[-len(self.actions):]
        self.affine = effects + dynamics.change[0]
        self.transition = np.eye(dynamics.scale.size) + dynamics.change[1:-len(self.actions)].T
        control = (effects - effects.mean(axis=0)).T / np.sqrt(len(self.actions))
        penalty = np.diag(np.maximum(dynamics.weights, 0.025))
        effort = 0.10 * np.eye(control.shape[1])
        value = penalty.copy()
        for _ in range(HORIZON):
            action_gradient = control.T @ value @ self.transition
            normal = effort + control.T @ value @ control
            updated = penalty + self.transition.T @ value @ self.transition - action_gradient.T @ np.linalg.solve(normal, action_gradient)
            value = (updated + updated.T) / 2
        self.value = value / max(1.0, float(np.linalg.norm(value, ord=2)))

    def encode(self, state):
        return self.dynamics.encode(state)

    def distance(self, states, target):
        return self.dynamics.distance(states, target)

    def choose(self, state, target, order, depth):
        if depth < 3:
            return self.dynamics.choose(state, target, order, depth)
        expected = self.transition @ state + self.affine[order]
        errors = np.clip(expected, self.dynamics.minimum, self.dynamics.maximum) - target
        distances = np.einsum("bi,ij,bj->b", errors, self.value, errors)
        return int(self.actions[order[int(distances.argmin())]])


def case(family, mode, draw):
    make = WORLDS[family]
    seed = f"stabilizing-exploration:{family}:{draw}"
    shared = dynamics = options = None
    for arm in ARMS:
        source = expose_public(make(family, mode, 0, f"training:{seed}"))
        try:
            world = CheckedTrials(source)
            horizon, fallback, floor = world.interface.horizon, world.interface.fallback, world.interface.fixed_retreat
            fit = ReplanningFit(world.interface, f"learner:{seed}", floor, previous={}, archives={})
            actions, probes = protected_prefix(world, fit, seed)
            common = probe_digest(fit.trials)
            if shared is None:
                shared = common
                dynamics = PulseEffects(actions, probes)
                options, _, _ = terminal_targets("steady_terminal", dynamics, fit.trials, actions)
            elif shared != common:
                raise ValueError("the guided controllers did not receive identical protected evidence")
            candidates, progress, planner = [], [], None
            if options is not None and arm != "ordinary":
                planner = dynamics if arm == "short_tracking" else StabilizingEffects(dynamics)
                candidates, progress = probe_targets(world, fit, planner, options, False, seed)
            fit.advance(world, BUDGET.fit, BUDGET.fit - world.spent)
            bank = build_bank(fit)
            bank["target_feedback"] = bank["compact"]
            if candidates:
                _, target, order = max(candidates, key=lambda item: item[0])
                bank["target_feedback"] = DeadlineController(TargetFeedback(planner, target, order, horizon, fallback))
            if world.spent != BUDGET.fit or source.blocked:
                raise ValueError("a target controller exceeded the registered protected fit budget")
        finally:
            source.close()

        screening = expose_public(make(family, mode, 0, f"screening:{seed}"))
        try:
            choice, _ = select(CheckedTrials(screening), bank, BUDGET.screen)
        finally:
            screening.close()
        value, _, approved, _ = assess(make, family, mode, seed, bank[choice])
        rewarded = [trial for trial in fit.trials if trial.returned > floor]
        first_reward = rewarded[0].start + len(rewarded[0].trace) + 1 if rewarded else None
        yield dict(family=family, regime=mode, draw=draw, arm=arm, common_hash=shared, available=options is not None,
                   forecast_error=dynamics.validation_error, progress=mean(progress) if progress else None, target_probes=len(progress),
                   target_rewards=len(candidates), total_rewards=len(rewarded), first_reward=first_reward,
                   approved=approved, choice=choice, value=value, released=value if approved else floor)


def study(family, shard, output):
    verify_replanning()
    rows = [row for draw in DRAWS[shard::SHARDS] for mode in REGIMES for row in case(family, mode, draw)]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    cells = []
    for mode in REGIMES:
        for arm in ARMS:
            group = [r for r in rows if (r["regime"], r["arm"]) == (mode, arm)]
            cells.append(dict(family=family, regime=mode, arm=arm, draws=len(group), available=sum(r["available"] for r in group),
                              approved=sum(r["approved"] for r in group), discovered=sum(r["first_reward"] is not None for r in group),
                              **{field: mean(v) if (v := [r[field] for r in group if r[field] is not None]) else None for field in
                                 ("forecast_error", "progress", "target_probes", "target_rewards", "total_rewards", "value", "released")}))
    write_csv(output / "stabilizing-exploration.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=FAMILIES, required=True)
    parser.add_argument("--shard", choices=range(SHARDS), type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    study(args.family, args.shard, args.output)
