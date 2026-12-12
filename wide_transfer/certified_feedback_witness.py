"""Evaluate feasible native-state controls independently of certified feedback."""

import argparse
from copy import copy
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from online_split_audit import lower_mean
from wide_transfer.certified_feedback_panel import FAMILIES, FeedbackEpisodes, oracle_upper
from wide_transfer.certified_feedback_study import lock
from wide_transfer.live_response_witness import FISH_BLOCK, FISH_LOOKAHEAD, FishWitness
from wide_transfer.panel import REGIMES
from wide_transfer.transport_learner import CheckedTrials


QUALIFIED = tuple(family for family, spec in FAMILIES.items() if spec.qualified)
DRAWS = range(1046000, 1046064)
SHARDS = 2


class ArcadeWitness:
    def __init__(self, task, regime):
        self.task, self.regime, self.commitment = task, regime, 0
        order = (3, 2, 1, 0) if regime == "actions" else range(len(task.actions))
        self.commands = tuple(task.actions[index] for index in order)
        self.goal = 8 if regime == "objective" else 6

    def forecast(self, first, second):
        state = copy(self.task.env.env)
        state.alien_map = state.alien_map.copy()
        state.f_bullet_map = state.f_bullet_map.copy()
        state.e_bullet_map = state.e_bullet_map.copy()
        gained = 0
        for step in range(12):
            payout, failed = state.act(self.commands[first if step < 3 else second])
            gained += int(payout)
            if failed:
                return gained - 3.0
            if self.task.completed + gained >= self.goal:
                return 20 - 0.03 * step
        occupied = np.flatnonzero(state.alien_map.any(axis=0))
        separation = abs(occupied - state.pos).min()
        advancing = np.flatnonzero(state.e_bullet_map[6:, state.pos])
        danger = (advancing[-1] + 1) * .25 if len(advancing) else 0
        return gained - .15 * separation - danger

    def action(self):
        if not self.commitment:
            bank = product(range(len(self.commands)), repeat=2)
            self.command, _ = max(bank, key=lambda pair: self.forecast(*pair))
            self.commitment = 3
        self.commitment -= 1
        return self.command


def angle_difference(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def torus_difference(delta):
    return (delta + .5) % 1 - .5


class RescueWitness:
    def __init__(self, task, regime):
        self.task, self.regime = task, regime
        self.commands = np.asarray(task.actions)
        if regime == "actions":
            self.commands = self.commands[:, ::-1].copy()
            self.commands[:, :, 0] *= -1

    def action(self):
        native = self.task.state
        agents, objects = native.searchers, native.targets
        remaining = np.asarray(objects.pos)[~np.asarray(objects.found)]
        if not len(remaining):
            return 0
        positions, speeds, headings = np.asarray(agents.pos), np.asarray(agents.speed), np.asarray(agents.heading)
        relative = torus_difference(remaining[None] - positions[:, None])
        distance = np.linalg.norm(relative, axis=2)
        eligible = ~self.task.credited if self.regime == "objective" and not self.task.credited.all() else np.ones(len(agents.pos), dtype=bool)
        targets = distance.argmin(axis=1)
        if len(remaining) > 1 and eligible.all() and targets[0] == targets[1]:
            choices = [(a, b) for a, b in product(range(len(remaining)), repeat=2) if a != b]
            targets = np.asarray(min(choices, key=lambda pair: distance[0, pair[0]] + distance[1, pair[1]]))
        position_target = remaining[targets]
        desired = relative[np.arange(len(targets)), targets]
        wanted_angle = np.arctan2(desired[:, 1], desired[:, 0])
        desired_speed = np.where(np.abs(angle_difference(wanted_angle - headings)) > .70, .005, .020)
        next_heading = headings[None] + np.pi * .25 * self.commands[:, :, 0]
        next_speed = np.clip(speeds[None] + .005 * self.commands[:, :, 1], .005, .020)
        direction = np.stack((np.cos(next_heading), np.sin(next_heading)), axis=2)
        predicted = positions[None] + direction * next_speed[:, :, None]
        progress = np.linalg.norm(torus_difference(position_target[None] - predicted), axis=-1)
        turning = np.abs(angle_difference(wanted_angle[None] - next_heading))
        cost = (progress + .025 * turning + .5 * abs(next_speed - desired_speed[None]))[:, eligible].sum(axis=1)
        return int(cost.argmin())


class PegWitness(FishWitness):
    def __init__(self, task, mode, draw):
        import mujoco

        self.simulator = mujoco
        self.native = task.env.physics
        self.model = self.native.model.ptr
        self.fork = mujoco.MjData(self.model)
        self.interval = round(task.env.control_timestep() / self.native.timestep())
        self.rng = np.random.default_rng(draw)
        self.actions = np.asarray(task.actions)
        if mode == "actions":
            self.actions = -np.roll(self.actions, 1, axis=1)
        self.model.actuator_gear[:] = (.65 if mode == "dynamics" else 1.0) * task.gear
        self.retain = mode == "objective"
        pairs = [("peg", "target_peg"), ("peg_tip", "target_peg_tip"), ("peg_grasp", "grasp"), ("peg_pinch", "pinch")]
        self.sites = np.asarray([[int(self.model.site(name).id) for name in pair] for pair in pairs])
        self.previous = np.zeros(FISH_LOOKAHEAD, dtype=int)
        self.pending = []

    def deviations(self, state):
        left, right = self.sites.T
        errors = np.linalg.norm(state.site_xpos[left] - state.site_xpos[right], axis=-1)
        return max(errors[:2]), max(errors[2:])

    def predict(self, sequence):
        mujoco, model, fork = self.simulator, self.model, self.fork
        mujoco.mj_copyData(fork, model, self.native.data.ptr)
        initial_target, initial_grasp = self.deviations(fork)
        focus_grasp = self.retain or (initial_target > .02 and initial_grasp > .04)
        losses, hold = [], 0
        for index, command in enumerate(sequence):
            fork.ctrl[:] = self.actions[command]
            mujoco.mj_step(model, fork, nstep=self.interval * FISH_BLOCK)
            target, grasp = self.deviations(fork)
            acceptable = grasp <= .012 if self.retain else target <= .01
            hold = hold + 1 if acceptable else 0
            if hold >= (4 if self.retain else 2):
                return -1 + index / FISH_LOOKAHEAD
            weighted = grasp + (.10 * target if not self.retain else 0.0) if focus_grasp else target + .35 * grasp
            losses.append(weighted)
        return min(losses) + .25 * losses[-1]

    def action(self):
        return super().action(None)


def trial(family, mode, draw):
    seed = f"certified-feedback-witness:{family}:{draw}"
    environment = FeedbackEpisodes(family, mode, 0, seed)
    try:
        world = CheckedTrials(environment)
        world.reset()
        if family == "insert_peg":
            policy = PegWitness(environment.task, mode, Random(seed).getrandbits(32))
        elif family == "search_and_rescue":
            policy = RescueWitness(environment.task, mode)
        else:
            policy = ArcadeWitness(environment.task, mode)
        for remaining in range(world.interface.horizon, 0, -1):
            action = policy.action() if remaining > 1 else world.interface.fallback
            _, outcome = world.step(action)
            if outcome.done:
                break
        if world.spent > world.interface.horizon + 1 or environment.blocked:
            raise ValueError("the native benchmark exceeded its registered interface")
        return dict(family=family, regime=mode, draw=draw, value=outcome.reward, steps=world.spent,
                    gain=outcome.reward > world.interface.fixed_retreat)
    finally:
        environment.close()


def study(family, mode, shard, output):
    lock()
    rows = [trial(family, mode, draw) for draw in DRAWS[shard::SHARDS]]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    floor = FAMILIES[family].baseline
    scaled = [(r["value"] - floor) / (1 - floor) for r in rows]
    lower = floor + (1 - floor) * lower_mean(scaled, .05 / (len(QUALIFIED) * len(REGIMES) * SHARDS))
    write_csv(output / "feedback-native-witness.csv", [dict(family=family, regime=mode, draws=len(rows),
                                                          value=mean(r["value"] for r in rows), lower=lower,
                                                          gains=sum(r["gain"] for r in rows),
                                                          upper=oracle_upper(family, mode, DRAWS[0]))])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=QUALIFIED, required=True)
    parser.add_argument("--regime", choices=REGIMES, required=True)
    parser.add_argument("--shard", choices=range(SHARDS), type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    study(args.family, args.regime, args.shard, args.output)
