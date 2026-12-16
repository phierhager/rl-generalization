"""Test whether a discovered landing transfers across states and action perturbations."""

import argparse
from dataclasses import dataclass
from pathlib import Path
from random import Random
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer.core import episode
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.goal_free_exploration_development import (PulseEffects, TargetFeedback, protected_prefix, probe_targets)
from wide_transfer.lander_controller_witness import FAMILY
from wide_transfer.panel import REGIMES
from wide_transfer.public_readout_development import expose_public
from wide_transfer.replanning_fit import ReplanningFit
from wide_transfer.replanning_panel import ReplanningEpisodes
from wide_transfer.spatial_fit import ContextPulse
from wide_transfer.stabilizing_exploration_development import StabilizingEffects
from wide_transfer.temporal_transfer_development import probe_digest
from wide_transfer.terminal_targets_development import terminal_targets
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.verify_replanning import verify_replanning


SOURCE_DRAW = 900786
SOURCE_HASH = "637bec514404fda2f17509d66e66a6f758ca179dc01a082ca4764e0e1dd13813"
SOURCE_FINISH = 4513
TEST_DRAWS = range(900800, 900864)
SHARDS = 4
ARMS = ("recorded_program", "stabilizing_feedback")
AGES = (0, 2, 4, 6, 7)
CHANGES = 6


class CapturedSeeds:
    def __init__(self, environment):
        self.environment = environment
        self.rng = environment.task.rng
        self.seeds = {}

    def getrandbits(self, width):
        seed = self.rng.getrandbits(width)
        self.seeds[self.environment.spent - 1] = seed
        return seed


class ExactReset:
    def __init__(self, seed):
        self.seed = seed

    def getrandbits(self, width):
        if width != 32:
            raise ValueError("the recorded native reset seed must use the registered generator width")
        return self.seed


@dataclass(frozen=True)
class Landing:
    dynamics: object
    target: object
    order: list
    reference: object
    reset_seed: int


def recover():
    seed = f"stabilizing-exploration:{FAMILY}:{SOURCE_DRAW}"
    environment = expose_public(ReplanningEpisodes(FAMILY, "stationary", 0, f"training:{seed}"))
    try:
        captured = CapturedSeeds(environment)
        environment.task.rng = captured
        world = CheckedTrials(environment)
        interface = world.interface
        fit = ReplanningFit(interface, f"learner:{seed}", interface.fixed_retreat, previous={}, archives={})
        actions, probes = protected_prefix(world, fit, seed)
        if probe_digest(fit.trials) != SOURCE_HASH:
            raise ValueError("the protected discovery evidence did not reproduce the reported run")
        dynamics = PulseEffects(actions, probes)
        targets, _, _ = terminal_targets("steady_terminal", dynamics, fit.trials, actions)
        stabilized = StabilizingEffects(dynamics)
        start = len(fit.trials)
        positives, _ = probe_targets(world, fit, stabilized, targets, False, seed)
        rewarded = [trial for trial in fit.trials[start:] if trial.returned > interface.fixed_retreat]
        if len(positives) != 1 or len(rewarded) != 1:
            raise ValueError("the source did not reproduce its single rewarded probe")
        _, target, order = positives[0]
        trace = rewarded[0]
        if trace.start + len(trace.trace) + 1 != SOURCE_FINISH or environment.blocked:
            raise ValueError("the recovered landing does not match its registered interaction and action evidence")
        return Landing(stabilized, target, order, trace, captured.seeds[trace.start])
    finally:
        environment.close()


class Substitution:
    def __init__(self, policy, age, action, horizon):
        self.policy, self.age, self.command, self.horizon = policy, age, action, horizon
        self.representation, self.fallback, self.guards = policy.representation, policy.fallback, {}
        self.table = {}

    def action(self, context, remaining, abort=False):
        chosen = self.policy.action(context, remaining, abort)
        return self.command if self.horizon - remaining == self.age and not abort else chosen


def rollout(landing, regime, seed, arm, exact=False, age=None, replacement=None):
    source = expose_public(ReplanningEpisodes(FAMILY, regime, 0, seed))
    try:
        world = CheckedTrials(source)
        horizon, fallback = world.interface.horizon, world.interface.fallback
        if exact:
            source.task.rng = ExactReset(landing.reset_seed)
        if arm == ARMS[0]:
            commands = tuple(action for _, action, _ in landing.reference.trace)
            candidate = ContextPulse(commands, horizon, fallback)
        else:
            candidate = TargetFeedback(landing.dynamics, landing.target, landing.order, horizon, fallback)
        if age is not None:
            candidate = Substitution(candidate, age, replacement, horizon)
        measured = episode(world, horizon + 1, DeadlineController(candidate))
        if exact:
            prefix = len(landing.reference.trace) if age is None else age
            if measured.observation != landing.reference.observation or measured.trace[:prefix] != landing.reference.trace[:prefix]:
                raise ValueError("the recorded landing trajectory did not replay before the intervention")
            if age is None and measured.returned != landing.reference.returned:
                raise ValueError("the recorded landing did not reproduce its payout")
        if source.blocked:
            raise ValueError("a replay left the registered protected interface")
        first = landing.dynamics.encode(measured.observation.public)
        reference = landing.dynamics.encode(landing.reference.observation.public)
        distance = float(landing.dynamics.distance(first, reference))
        return measured.returned, distance, world.spent
    finally:
        source.close()


def perturbed(landing):
    for arm in ARMS:
        value, distance, spent = rollout(landing, "stationary", "exact-source-replay", arm, exact=True)
        yield dict(family=FAMILY, regime="stationary", arm=arm, age=None, replicate=0, replaced=None,
                   value=value, initial_distance=distance, spent=spent)
    for eighths in AGES:
        age = eighths * len(landing.reference.trace) // 8
        original = landing.reference.trace[age][1]
        alternatives = [int(a) for a in landing.dynamics.actions if a != original]
        chosen = Random(f"landing-counterfactual:{eighths}").sample(alternatives, min(CHANGES, len(alternatives)))
        for index, command in enumerate(chosen):
            for arm in ARMS:
                value, distance, spent = rollout(landing, "stationary", "exact-source-replay", arm,
                                                exact=True, age=age, replacement=command)
                yield dict(family=FAMILY, regime="stationary", arm=arm, age=age, replicate=index, replaced=command,
                           value=value, initial_distance=distance, spent=spent)


def study(regime, shard, output):
    verify_replanning()
    landing = recover()
    if regime == "perturbations":
        rows = list(perturbed(landing))
    else:
        rows = []
        for draw in TEST_DRAWS[shard::SHARDS]:
            for arm in ARMS:
                value, distance, spent = rollout(landing, regime, f"discovered-landing-fresh:{draw}", arm)
                rows.append(dict(family=FAMILY, regime=regime, draw=draw, arm=arm,
                                 value=value, initial_distance=distance, spent=spent))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    cells = []
    ages = sorted({r["age"] for r in rows if r.get("age") is not None}) if regime == "perturbations" else []
    for age in (None, *ages):
        for arm in ARMS:
            group = [r for r in rows if (r["arm"], r.get("age")) == (arm, age)]
            cells.append(dict(regime=regime, arm=arm, age=age, trials=len(group), landings=sum(r["value"] == 1 for r in group),
                              value=mean(r["value"] for r in group), initial_distance=mean(r["initial_distance"] for r in group)))
    write_csv(output / "discovered-landing-replay.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--regime", choices=(*REGIMES, "perturbations"), required=True)
    parser.add_argument("--shard", choices=range(SHARDS), type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    study(args.regime, args.shard, args.output)
