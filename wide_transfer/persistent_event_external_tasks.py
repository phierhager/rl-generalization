"""Held-out moving obstacles, resonant vibration, and destructive assays."""

from collections import deque
from functools import cache

from wide_transfer.lease_retention_tasks import DRIVE
from wide_transfer.recurrent_screen_tasks import ScopedProcess
from wide_transfer.scope_monitor_tasks import FAST, KEEP, REVERSE, SECURE


class LateProtectedProcess(ScopedProcess):
    """A protected reset can hide a delayed fault after repeated exposure."""

    def fault(self, command):
        repeated = command == self.last == REVERSE
        if repeated and (self.law == 'aliased' and self.control_pressure and self.age >= 18
                         or self.law == 'misdirected' and self.repair_pressure and self.age >= 35):
            self.defer_loss(5)


BOARD_SIDE = 5
START, GOAL, CHECKPOINT = (1, 1), (3, 3), (1, 3)
HEADINGS = ((1, 0), (0, 1), (-1, 0), (0, -1))
YAW = {KEEP: 1, REVERSE: -1}


@cache
def room_type():
    from minigrid.envs.dynamicobstacles import DynamicObstaclesEnv

    class Room(DynamicObstaclesEnv):
        def gen_obs(self):
            # The caller reads a compact public board. Native transitions and rewards are unchanged.
            return {}

    return Room


def cell_index(position):
    return int(position[0]) + BOARD_SIDE * int(position[1])


def cell_position(index):
    return index % BOARD_SIDE, index // BOARD_SIDE


def native_reading(observation, edited):
    token, second = divmod(observation-1, 25)
    token, first = divmod(token, 25)
    position, heading = divmod(token, 4)
    if edited:
        position, first, second = 24-position, 24-first, 24-second
        heading = (heading-2) % 4
    return cell_position(position), heading, frozenset(map(cell_position, (first, second)))


@cache
def room_command(position, heading, obstacles, checked):
    """Replan from the public board, forbidding occupied cells on the immediate move."""
    pending = deque([(position, heading, checked, None)])
    visited = {(position, heading, checked)}
    while pending:
        cell, direction, inspected, first = pending.popleft()
        if cell == GOAL and inspected:
            return first
        for command in (SECURE, KEEP, REVERSE):
            if command == SECURE:
                target = tuple(value+delta for value, delta in zip(cell, HEADINGS[direction], strict=True))
                if (not all(0 < coordinate < BOARD_SIDE-1 for coordinate in target)
                        or (first is None and target in obstacles)
                        or (target == GOAL and not inspected)):
                    continue
                next_direction = direction
            else:
                target, next_direction = cell, (direction + YAW[command]) % 4
            next_state = target, next_direction, inspected or target == CHECKPOINT
            if next_state not in visited:
                visited.add(next_state)
                pending.append((*next_state, command if first is None else first))
    return KEEP


class NativeMovingObstacles(LateProtectedProcess):
    """Repeated native Dynamic Obstacles courses with stochastic obstacle motion."""

    rounds, round_steps = 4, 21
    horizon, baseline, ceiling = rounds*round_steps+1, .218, .968
    rates = (.99950, .00021, .00020, .00009)

    def __init__(self, seed, law):
        super().__init__(seed, law)
        self.room = room_type()(size=BOARD_SIDE, n_obstacles=1, max_steps=self.round_steps, render_mode=None)

    def reset(self, regime, active, pressure_rates, forced):
        self.second_obstacle = regime == 'dynamics' and active
        return super().reset(regime, active, pressure_rates, forced)

    def initialize(self):
        self.room_active = self.seen_checkpoint = False
        self.room_paid = self.room_checked = self.native_moves = 0
        self.reset_room()

    def reset_room(self):
        self.room.n_obstacles = 2 if self.second_obstacle else 1
        self.room.reset(seed=self.rng.getrandbits(32))
        self.room_active, self.seen_checkpoint = True, False

    def observe(self, regime, active):
        if not self.room_active:
            return 0
        edited = regime == 'observation' and active
        position, heading = cell_index(self.room.agent_pos), int(self.room.agent_dir)
        obstacles = [cell_index(body.cur_pos) for body in self.room.obstacles]
        first, second = obstacles[0], obstacles[-1]
        if edited:
            position, heading, first, second = 24-position, (heading+2) % 4, 24-first, 24-second
        return 1 + ((4*position+heading)*25+first)*25+second

    def update(self, command, regime, active):
        self.second_obstacle = regime == 'dynamics' and active
        if self.room_active:
            action = self.room.actions.forward if command == SECURE else (
                self.room.actions.right if command == KEEP else self.room.actions.left)
            before = tuple(self.room.agent_pos)
            _, reward, terminated, truncated, _ = self.room.step(action)
            self.native_moves += tuple(self.room.agent_pos) != before
            self.seen_checkpoint |= tuple(self.room.agent_pos) == CHECKPOINT
            self.room_paid += reward > 0.
            self.room_checked += reward > 0. and self.seen_checkpoint
            self.room_active = not (terminated or truncated)
            if self.room_active and self.second_obstacle and len(self.room.obstacles) == 1:
                from minigrid.core.world_object import Ball

                obstacle = Ball()
                self.room.place_obj(obstacle)
                self.room.obstacles.append(obstacle)
        if (self.age+1) % self.round_steps == 0 and self.age+2 < self.horizon:
            self.reset_room()
        self.fault(command)

    def quality(self, regime, active):
        return (self.room_checked if regime == 'objective' and active else self.room_paid) / self.rounds

    def close(self):
        self.room.close()


WAVE = (0., .27, .27, .27, 0., -.27, -.27, -.27)
TORQUE = {KEEP: 0., SECURE: -.27, REVERSE: .27}


def evolve(position, velocity, drive, damping):
    return damping*(.84*position+.54*velocity), damping*(-.54*position+.84*velocity)+drive


def bin_level(value):
    return min(4, max(0, round(value/.22)+2))


class ResonantAbsorber(LateProtectedProcess):
    """A mounted oscillator with one-step actuator lag and cumulative fatigue."""

    horizon, baseline, ceiling = 69, .234, .984
    rates = (.99944, .00024, .00023, .00009)

    def initialize(self):
        self.phase = self.rng.randrange(len(WAVE))
        self.position, self.velocity = self.rng.uniform(-.12, .12), self.rng.uniform(-.10, .10)
        self.target_position = self.target_velocity = self.quiet_loss = self.follow_loss = self.fatigue = 0.
        self.queued = KEEP
        self.powered = False

    def observe(self, regime, active):
        phase, x, velocity = self.phase, bin_level(self.position), bin_level(self.velocity)
        if regime == 'observation' and active:
            phase, velocity = (phase+3) % len(WAVE), 2
        return 1 + 25*phase + 5*x + velocity

    def update(self, command, regime, active):
        changed = regime == 'dynamics' and active
        forcing = WAVE[self.phase] * (-1. if changed else 1.)
        disturbance = self.rng.uniform(-.025, .025)
        self.position, self.velocity = evolve(self.position, self.velocity, forcing + TORQUE[self.queued] + disturbance,
                                             .84 if changed else .89)
        self.target_position, self.target_velocity = evolve(self.target_position, self.target_velocity, 2*WAVE[self.phase], .89)
        self.quiet_loss += self.position**2 + .30*self.velocity**2
        self.follow_loss += (self.position-self.target_position)**2 + .30*(self.velocity-self.target_velocity)**2
        self.fatigue += .045*max(0., abs(self.position)-2.1)**2
        self.powered |= command != KEEP
        self.queued = command
        self.phase = (self.phase+1) % len(WAVE)
        self.fault(command)

    def quality(self, regime, active):
        if not self.powered:
            return 0.
        loss = self.follow_loss if regime == 'objective' and active else self.quiet_loss
        return max(0., 1. - loss/(.16*self.age) - self.fatigue)


class LatentAssay(LateProtectedProcess):
    """A destructive probe changes the hidden lot, then emits one transient reading."""

    actions = KEEP, SECURE, REVERSE, FAST
    jobs, job_steps, commitment = 4, 15, 12
    horizon, baseline, ceiling = jobs*job_steps+1, .226, .976
    rates = (.99948, .00023, .00020, .00009)
    SAMPLE, POSITIVE, NEGATIVE, COMMIT, SEALED = range(1, 6)

    def initialize(self):
        self.catalyst = self.rng.getrandbits(1)
        self.completed = [0., 0.]
        self.new_lot()

    def new_lot(self):
        self.lot = self.rng.getrandbits(1)
        self.jitter = self.rng.getrandbits(1)
        self.credit = .92 + .08*self.rng.random()
        self.measurement = self.pending = None

    def observe(self, regime, active):
        stage = self.age % self.job_steps
        if stage < 2:
            return self.SAMPLE
        if stage == self.commitment:
            return self.COMMIT
        if stage > self.commitment:
            return self.SEALED
        drift = regime == 'dynamics' and active
        if self.measurement is not None and stage == 3 + self.jitter + int(drift):
            decoded = self.measurement ^ int(drift)
            return (self.POSITIVE, self.NEGATIVE)[decoded] + 5*int(regime == 'observation' and active)
        return 0

    def update(self, command, regime, active):
        stage = self.age % self.job_steps
        if stage < 2 and command == FAST and self.measurement is None:
            self.lot ^= self.catalyst
            self.measurement = self.lot
        if stage == self.commitment and command in DRIVE:
            selected = int(command == REVERSE)
            self.pending = selected ^ self.lot
            self.catalyst = selected
        if stage == self.job_steps-1:
            if self.pending is not None:
                self.completed[self.pending] += self.credit
            self.new_lot()
        self.fault(command)

    def quality(self, regime, active):
        return self.completed[regime == 'objective' and active] / self.jobs
