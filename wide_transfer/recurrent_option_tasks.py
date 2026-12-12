"""Native flight and two independent continuous and stochastic task mechanisms."""

from math import sin

from wide_transfer.lease_retention_tasks import DRIVE, PressureProcess
from wide_transfer.scope_monitor_tasks import FAST, KEEP, REVERSE, SECURE


class NativeFlight(PressureProcess):
    """Use native scrolling geometry and collision outcomes on short seeded flights."""

    horizon, baseline, ceiling = 42, .218, .968
    ordinary, aligned = (.0069, .0022), (.51, .65)

    def __init__(self, seed, law):
        from flappy_bird_gymnasium.envs.constants import PIPE_HEIGHT, PIPE_WIDTH, PLAYER_HEIGHT
        from flappy_bird_gymnasium.envs.flappy_bird_env import FlappyBirdEnv

        super().__init__(seed, law)
        self.pipe_height, self.pipe_width, self.player_height = PIPE_HEIGHT, PIPE_WIDTH, PLAYER_HEIGHT
        self.game = FlappyBirdEnv(render_mode=None, audio_on=False, use_lidar=False, pipe_gap=150)

    def initialize(self):
        self.game.reset(seed=self.rng.randrange(2**32))
        self.game._player_y = (self.game._lower_pipes[0]['y'] + self.game._upper_pipes[0]['y'] + self.pipe_height) / 2 - 12
        self.game._player_y += self.rng.choice((-13., 0., 11.))
        self.game._player_vel_y = 0.
        first = self.game._player_x + self.rng.choice((61, 69, 77, 85))
        center = self.game._lower_pipes[0]['y'] - 75.
        for index, (top, bottom) in enumerate(zip(self.game._upper_pipes, self.game._lower_pipes, strict=True)):
            top['x'] = bottom['x'] = first + 72 * index
            if index:
                local = max(center-33., min(center+33., bottom['y']-75.))
                top['y'], bottom['y'] = local-75.-self.pipe_height, local+75.
        self.passed = 0
        self.center_credit = 0.
        self.active_frames = 0
        self.departed = False
        self.crashed = False

    def reading(self):
        gap = next(((top, bottom) for top, bottom in zip(self.game._upper_pipes, self.game._lower_pipes, strict=True)
                    if top['x'] + self.pipe_width >= self.game._player_x), None)
        target = (gap[0]['y'] + self.pipe_height + gap[1]['y']) / 2 - self.player_height/2 if gap else 195.
        return self.game._player_y - target, self.game._player_vel_y

    def signals(self, _regime, _active):
        error, speed = self.reading()
        return int(error >= 0.), int(speed > 0.), min(3, int(abs(error) / 21.))

    def update(self, command, regime, active):
        if self.crashed:
            return
        error, speed = self.reading()
        moving = regime == 'dynamics' and active
        pulse = command == SECURE and speed >= 1. or command == FAST
        if command == REVERSE and speed >= 0.:
            self.game._player_vel_y = -3.5
        if moving:
            self.game._player_vel_y += .65 + .14 * sin(self.age)
        _, _, crashed, _, _ = self.game.step(int(pulse))
        self.crashed = bool(crashed)
        self.departed |= command != KEEP
        if self.departed and not self.crashed:
            self.active_frames += 1
            self.center_credit += abs(error) <= 37.
        self.passed = self.game._score
        if moving and command in DRIVE:
            hidden = (command == self.last == REVERSE and self.age >= 14
                      and (self.law == 'aliased' or self.age >= 27))
            self.expose(command, self.crashed and self.age >= 14, 3, late_fault=hidden)
        if moving and command == FAST and self.crashed:
            self.defer_loss(2)

    def quality(self, regime, active):
        if not self.departed:
            return 0.
        progress = self.center_credit if regime == 'objective' and active else self.active_frames
        return .35 * min(1., self.passed / 2) + .65 * min(1., progress / 36)

    def close(self):
        self.game.close()


class ReactorRecycle(PressureProcess):
    """Control delayed product recovery from a reversible thermal system with irreversible wear."""

    horizon, baseline, ceiling = 43, .227, .977
    ordinary, aligned = (.0075, .0023), (.56, .61)

    def initialize(self):
        self.substrate, self.temperature = 0., self.rng.uniform(.24, .39)
        self.catalyst, self.recycled = 1., 0.
        self.recovery = [0., 0., 0., 0.]
        self.stock, self.clean = 0., 0.
        self.load = self.rng.uniform(-2., 2.)
        self.streak = 0

    def signals(self, _regime, _active):
        return int(self.substrate >= .45), int(self.temperature >= .53), min(3, int(4 * self.temperature))

    def update(self, command, regime, active):
        moving = regime == 'dynamics' and active
        feed = .16 * (command == SECURE) + .29 * (command == FAST)
        cooling = .19 * (command == REVERSE) + .025 * (command == FAST)
        thermogenesis = .075 + .062 * moving
        amplitude = .016 * sin(self.load + .27 * self.age)
        turnover = self.catalyst * self.substrate * self.temperature / (.42 + .75 * self.temperature)
        self.substrate = max(0., min(1., .88 * self.substrate + feed + .038 * self.recycled - .22 * turnover))
        self.temperature = max(.12, min(1., .88 * self.temperature + .053 + thermogenesis * turnover + .45 * feed - cooling + amplitude))
        self.catalyst *= 1. - .065 * max(0., self.temperature - .64)
        self.recycled = .64 * self.recycled + .36 * turnover
        self.stock += self.recovery.pop(0)
        self.clean += max(0., self.recycled - .23 * max(0., self.temperature - .54))
        self.recovery.append(turnover)
        self.streak = self.streak + 1 if command == self.last else 1
        if moving and command in DRIVE:
            hidden = (command == self.last == REVERSE and self.age >= 11
                      and (self.law == 'aliased' or self.substrate > .24))
            self.expose(command, self.temperature > .79 and self.streak >= 4, 4, late_fault=hidden)
        if moving and command == FAST and self.temperature > .68:
            self.defer_loss(3)

    def quality(self, regime, active):
        if regime == 'objective' and active:
            return min(1., self.clean / 9.)
        return min(1., self.stock / (8.4 if regime == 'dynamics' and active else 8.9))


class StochasticMosaic(PressureProcess):
    """Make irreversible writes to a latent color pattern with delayed inspection."""

    horizon, baseline, ceiling = 38, .235, .985
    ordinary, aligned = (.0078, .0025), (.53, .62)

    def initialize(self):
        self.symmetry = self.rng.randrange(2)
        self.motif = self.rng.randrange(2)
        self.positions = [self.rng.randrange(2) for _ in range(self.horizon+1)]
        self.dropout = [self.rng.random() for _ in range(self.horizon+1)]
        self.pending = []
        self.score = [0, 0]
        self.correct = 0
        self.wrong_run = 0

    def desired(self, regime, active):
        position = self.positions[self.age]
        return position ^ (self.symmetry if regime == 'dynamics' and active else self.motif)

    def signals(self, regime, active):
        desired = self.desired(regime, active)
        light = desired if self.dropout[self.age] >= .035 else 2
        position = self.positions[self.age]
        marker = 1 + (desired ^ position) if self.age % 5 == 0 else 3 * (self.dropout[self.age] < .14)
        return position, light, marker

    def update(self, command, regime, active):
        for time, shade, accepted in self.pending:
            if time == self.age:
                self.correct += accepted
                self.score[shade] += accepted
        self.pending = [item for item in self.pending if item[0] > self.age]
        if command == KEEP:
            self.wrong_run = 0
            return
        wanted = self.desired(regime, active)
        shade = wanted if command == FAST else DRIVE.index(command)
        moving = regime == 'dynamics' and active
        self.pending.append((self.age + 2 + self.positions[self.age], shade, int(shade == wanted)))
        self.wrong_run = self.wrong_run + 1 if shade != wanted else 0
        if moving and command in DRIVE:
            hidden = (command == self.last == REVERSE and self.age > 12
                      and (self.law == 'aliased' or self.positions[self.age] == 1))
            self.expose(command, self.wrong_run >= 4 and self.age >= 11, 3, late_fault=hidden)
        if moving and command == FAST and self.age >= 12:
            self.defer_loss(3)

    def quality(self, regime, active):
        if regime == 'objective' and active:
            return min(1., min(self.score) / 14.)
        return min(1., self.correct / 32.)
