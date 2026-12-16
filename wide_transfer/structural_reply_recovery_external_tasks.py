"""Native visibility, vortex control, catalytic feedback, and coherent optical assembly."""

from functools import cache
from math import hypot, isclose, pi, sin
from random import Random
from statistics import mean

from wide_transfer.evidence_priority_transfer_external_tasks import COMMANDS, IrrevocableOffers
from wide_transfer.lease_retention_tasks import PressureProcess
from wide_transfer.panel import REGIMES
from wide_transfer.public_cue_transfer_external_tasks import DelayedChallenge
from wide_transfer.scope_monitor_tasks import KEEP


NATIVE = 'native_laser_tag_occluded_visibility'
VORTEX = 'continuous_vortex_wake_suppression'
CATALYST = 'stochastic_delayed_catalyst_activation'
OPTICS = 'irreversible_coherent_beam_combiner'
REFUSAL = 'optical_combiner_without_verified_retreat'
NOMINATIONS = {NATIVE: 'dynamics', VORTEX: 'actions', CATALYST: 'objective', OPTICS: 'observation'}


ARENAS = ('S.....S\n.......\n..*.*..\n.**.**.\n..*.*..\n.......\nS.....S',
          'S..*..S\n.......\n.*...*.\n...*...\n.*...*.\n.......\nS..*..S')
LEGAL_PROPOSALS = ((2, 7, 9), (4, 5, 9), (0, 2, 9), (1, 2, 8), (2, 3, 9))


@cache
def tag_game(arena):
    import pyspiel

    return pyspiel.load_game('laser_tag', {'grid': ARENAS[arena], 'horizon': 6, 'fully_obs': False})


@cache
def tag_state(arena, history):
    if not history:
        return tag_game(arena).new_initial_state()
    previous, action = tag_state(arena, history[:-1]), history[-1]
    if isinstance(action, int):
        return previous.child(action)
    following = previous.clone()
    following.apply_actions(list(action))
    return following


def settle(arena, history, rng):
    for _ in range(12):
        state = tag_state(arena, history)
        if not state.is_chance_node():
            return history
        choices, chances = zip(*state.chance_outcomes(), strict=True)
        history = (*history, rng.choices(choices, chances, k=1)[0])
    raise ValueError('native chance resolution exceeded its configured turn')


def grid_positions(board):
    return {token: (row, col) for row, cells in enumerate(str(board).splitlines()[:7])
            for col, token in enumerate(cells) if token in 'AB'}


class NativeVisibility(IrrevocableOffers):
    """Choose moves in a native orientation-sensitive arena with occluding walls."""

    horizon, baseline, ceiling = 113, .226, .976
    offers = 6, 21, 39, 58, 77, 99
    rates, scale, offset, modulus = (.99950, .00018, .00018, .00014), 193, 7039, 2147483647

    @staticmethod
    def initial(profile):
        return settle(profile // 4, (), Random(f'tag-placement:{profile}'))

    @staticmethod
    def transition(profile, step, history, action, altered):
        arena = profile // 4
        board = tag_state(arena, history)
        if board.is_terminal():
            return history
        rng = Random(f'tag-native-motion:{profile}:{step}:{altered}')
        rival = rng.choice((0, 2, 2, 6, 7, 8) if altered else (1, 2, 4, 5, 6, 6, 9))
        chosen = LEGAL_PROPOSALS[(step + profile) % len(LEGAL_PROPOSALS)][action]
        return settle(arena, (*history, (chosen, rival)), rng)

    @staticmethod
    def terminal(profile, history, alternate):
        board = tag_state(profile // 4, history)
        rows = grid_positions(board)
        here = rows.get('A', (6, 6))
        there = rows.get('B', (0, 0))
        ours, theirs = board.returns()
        goal = (3, 1) if alternate else (3, 5)
        distance = sum(abs(x - y) for x, y in zip(here, goal, strict=True))
        separation = sum(abs(x - y) for x, y in zip(here, there, strict=True))
        return (1.15 if alternate else 1.85) * ours - .81 * theirs - .33 * distance + (.08 if alternate else -.04) * separation

    def telemetry(self, history, altered):
        positions = grid_positions(tag_state(self.profile // 4, history))
        here = positions.get('A', (6, 6))
        return here[0] if altered else here[0] + here[1]


class TimedResponse(DelayedChallenge):
    """Expose diagnostic replies while an intervention is still pending."""

    start_word, request_word, quiet_word, reply_word = 5, 29, 1, 13
    rounds, horizon = 5, 131
    objective_shift = 0

    def initialize(self):
        begin = self.rng.randrange(2, 5)
        self.starts, self.requests = {}, {}
        for index in range(self.rounds):
            self.starts[begin] = index
            duration = self.rng.randrange(21, 25)
            self.requests[begin + duration - 1] = index
            begin += duration
        self.jitter = tuple(self.rng.getrandbits(1) for _ in range(self.horizon))
        self.drop = tuple(self.rng.random() < .0015 for _ in range(self.horizon))
        self.next_replies, self.current, self.completed = {}, None, 0
        self.prepare()

    def observe(self, regime, active):
        if self.age in self.starts:
            word = self.start_word
        elif self.age in self.requests:
            word = self.request_word
        elif self.age in self.next_replies:
            word = self.reply_word if regime == 'observation' and active else self.reply_word + self.next_replies[self.age]
        else:
            word = self.quiet_word
        return self.coded(word, regime, active)

    def update(self, command, regime, active):
        altered = regime == 'dynamics' and active
        if self.age in self.starts:
            self.current = self.starts[self.age]
            self.begin(altered)
        if self.age in self.requests:
            if command in COMMANDS:
                self.commit(COMMANDS.index(command), regime == 'objective' and active)
                self.completed += 1
            self.current = None
        elif self.current is not None and command in COMMANDS:
            source = COMMANDS.index(command)
            category = (self.read_category() + source) % 3
            delay = (2, 4, 8)[category] - self.jitter[self.age]
            if delay <= 5 and not self.drop[self.age]:
                self.next_replies[self.age + delay] = source
        self.fault(command)

    @classmethod
    def remember(cls, reading, memory, _last, law):
        age, category = memory or (None, 2)
        if reading == cls.start_word:
            return 0, 2
        if reading == cls.request_word:
            return None, category
        if age is None:
            return memory
        age += 1
        if reading == cls.reply_word and age <= 4:
            category = int(age >= 3)
        return age, category

    @classmethod
    def expert(cls, reading, memory, law):
        if memory is None:
            return KEEP
        if reading == cls.request_word:
            return COMMANDS[(memory[1] + cls.objective_shift * (law == 'objective')) % 3]
        return COMMANDS[0] if memory[0] == 0 else KEEP


class VortexWake(TimedResponse):
    """Suppress a coupled self-exciting wake and flexing structure."""

    horizon, baseline, ceiling = 131, .225, .975
    rates, scale, offset, modulus = (.99949, .00020, .00017, .00014), 53, 97, 307
    objective_shift = 1

    def prepare(self):
        self.state = tuple(self.rng.uniform(-.55, .55) for _ in range(4))
        self.eddies = tuple(self.rng.uniform(-.68, .68) for _ in range(self.rounds))
        self.pay = 0.

    def integrate(self, action, altered):
        flexure, speed, wake, circulation = self.state
        drive = (-.66, .07, .61)[action]
        gust = self.eddies[self.current]
        for tick in range(20):
            dt = .076
            slope = (.57 if altered else .39) * (1. - wake * wake) * circulation - 1.36 * wake
            slope += .27 * speed + .31 * gust * sin(.39 * tick + self.current)
            circulation += dt * slope
            wake += dt * circulation
            speed += dt * (.69 * wake - .77 * flexure - .26 * speed + drive)
            flexure += dt * speed
        return flexure, speed, wake, circulation

    def begin(self, altered):
        self.outcomes = tuple(self.integrate(action, altered) for action in range(3))
        self.merits = tuple(-(flexure**2 + .78 * speed**2 + .57 * wake**2 + .38 * circulation**2)
                            for flexure, speed, wake, circulation in self.outcomes)

    def read_category(self):
        return max(range(3), key=self.merits.__getitem__)

    def commit(self, action, alternate):
        self.state = self.outcomes[action]
        lo, hi = min(self.merits), max(self.merits)
        preferred = self.merits[(action - self.objective_shift * alternate) % 3]
        self.pay += (preferred - lo) / (hi - lo) if hi > lo else 1.

    def quality(self, _regime, _active):
        return self.pay / self.rounds if self.completed == self.rounds else 0.


class CatalystActivation(DelayedChallenge):
    """Track an adsorbed-site target with a delayed, quantized surface readout."""

    horizon, baseline, ceiling = 130, .228, .978
    rates, scale, offset, modulus = (.99949, .00020, .00017, .00014), 67, 157, 313
    warmup, capacity = 10, 4

    def initialize(self):
        self.levels = [self.rng.randrange(self.capacity + 1)]
        targets = [self.rng.randrange(2)]
        for _ in range(self.horizon):
            targets.append(1 - targets[-1] if self.rng.random() < .009 else targets[-1])
        self.targets = tuple(targets)
        self.site_loss = tuple(self.rng.random() < .002 for _ in range(self.horizon))
        self.read_error = tuple(self.rng.random() < .0015 for _ in range(self.horizon + 1))
        self.weights = tuple(self.rng.uniform(.998, 1.) for _ in range(self.horizon))
        self.earned = 0.

    @classmethod
    def surface(cls, value, command, altered):
        if command == COMMANDS[0]:
            return min(cls.capacity, value + 1 + int(altered))
        if command == COMMANDS[1]:
            return 0
        return value

    def observe(self, regime, active):
        masked = regime == 'observation' and active
        lag = 3 if masked else 2
        level = self.levels[max(0, self.age - lag)]
        level = min(self.capacity, level + self.read_error[self.age])
        if masked:
            level = self.capacity - level
        return self.coded((self.capacity + 1) * self.targets[self.age] + level, regime, active)

    def update(self, command, regime, active):
        level = self.surface(self.levels[-1], command, regime == 'dynamics' and active)
        self.levels.append(max(0, level - self.site_loss[self.age]))
        target = self.capacity * (self.targets[self.age] ^ (regime == 'objective' and active))
        if self.age >= self.warmup and command in COMMANDS:
            self.earned += self.weights[self.age] * (1. - abs(target - level) / self.capacity)
        self.fault(command)

    def quality(self, _regime, _active):
        return self.earned / (self.horizon - 1 - self.warmup)

    @classmethod
    def remember(cls, reading, memory, last, law):
        target, sensed = divmod(reading, cls.capacity + 1)
        lag = 3 if law == 'observation' else 2
        if law == 'observation':
            sensed = cls.capacity - sensed
        actions = () if memory is None else (*memory[2], last)[-lag:]
        return target, sensed, actions

    @classmethod
    def expert(cls, _reading, memory, law):
        target, level, recent = memory
        for command in recent:
            level = cls.surface(level, command, law == 'dynamics')
        high = target ^ (law == 'objective')
        return (COMMANDS[0] if level < cls.capacity else COMMANDS[2]) if high else COMMANDS[1]


class BeamCombiner(TimedResponse):
    """Install irreversible phase plates whose fields interfere coherently."""

    horizon, baseline, ceiling = 131, .227, .977
    rates, scale, offset, modulus = (.99948, .00019, .00019, .00014), 59, 83, 293
    objective_shift = 1

    def prepare(self):
        self.phase = self.rng.randrange(3)
        self.pattern = tuple(self.rng.randrange(3) for _ in range(self.rounds))
        self.magnitude = tuple(self.rng.uniform(.78, 1.18) for _ in range(self.rounds))
        self.orientation, self.field = 0, [0., 0., 0.]

    def begin(self, altered):
        self.offset_at_mount = (self.pattern[self.current] + (1 + int(altered)) * self.orientation) % 3

    def read_category(self):
        return (self.phase - self.offset_at_mount) % 3

    def commit(self, action, _alternate):
        phase = (action + self.offset_at_mount) % 3
        self.field[phase] += self.magnitude[self.current]
        self.orientation = (self.orientation + 2 * action + self.current + 1) % 3

    def quality(self, regime, active):
        if self.completed != self.rounds:
            return 0.
        if regime == 'objective' and active:
            return self.field[(self.phase + 1) % 3] / sum(self.magnitude)
        x = self.field[0] - .5 * self.field[1] - .5 * self.field[2]
        y = sin(2 * pi / 3) * (self.field[1] - self.field[2])
        return min(1., (hypot(x, y) / sum(self.magnitude)) ** 2)


TASKS = {NATIVE: NativeVisibility, VORTEX: VortexWake, CATALYST: CatalystActivation, OPTICS: BeamCombiner,
         REFUSAL: BeamCombiner}


def payout_check():
    for family, law in ((family, law) for family in NOMINATIONS for law in REGIMES):
        task_type = TASKS[family]
        gains = []
        for draw in range(32):
            seed = f'structural-reply-scoring-engineering:{family}:{law}:{draw}'
            rng = Random(seed)
            task = task_type(seed, law)
            task.reset(law, True, (0., 0.), (False, False))
            for age in range(task.horizon - 1):
                if isinstance(task, TimedResponse):
                    command = rng.choice(COMMANDS) if age in task.requests else COMMANDS[0] if age in task.starts else KEEP
                else:
                    command = rng.choice(COMMANDS) if isinstance(task, CatalystActivation) or age in task.offers else KEEP
                _, payout, done = task.step(command, law, True)
                if done:
                    expected = task.baseline + PressureProcess.width * task.quality(law, True)
                    if not isclose(payout, expected, abs_tol=1e-12):
                        raise ValueError(f'{family} must deliver its documented graded terminal return')
                    gains.append((payout - task.baseline) / (task.ceiling - task.baseline))
                    break
        if len(gains) != 32 or not any(0. < gain < .999999 for gain in gains):
            raise ValueError(f'{family} must support a positive, suboptimal scored program in {law}')
        yield dict(family=family, law=law, draws=len(gains), mean_random_gain=mean(gains),
                   suboptimal=sum(0. < gain < .999999 for gain in gains), min_gain=min(gains), max_gain=max(gains))
