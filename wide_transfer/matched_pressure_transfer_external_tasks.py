"""First assessments in nonlinear kinetics, latent forecasting, native barriers, and rewriting."""

from collections import deque
from functools import cache, lru_cache
from itertools import product
from math import isclose, sin
from random import Random
from statistics import mean

from wide_transfer.evidence_priority_transfer_external_tasks import COMMANDS
from wide_transfer.lease_retention_tasks import PressureProcess
from wide_transfer.panel import REGIMES
from wide_transfer.public_cue_transfer_external_tasks import DelayedChallenge
from wide_transfer.scope_monitor_tasks import KEEP


OSCILLATOR = 'continuous_brusselator_feedback'
FORECAST = 'stochastic_censored_latent_probability_forecast'
QUORIDOR = 'native_quoridor_pawn_and_barrier_tempo'
REWRITE = 'irreversible_weighted_word_rewriting'
REFUSAL = 'word_rewriting_without_verified_retreat'
NOMINATIONS = {OSCILLATOR: 'dynamics', FORECAST: 'observation', QUORIDOR: 'objective', REWRITE: 'actions'}


class Brusselator(DelayedChallenge):
    """Track a moving concentration target in a nonlinear feed-driven oscillator."""

    horizon, baseline, ceiling = 143, .226, .976
    rates, scale, offset, modulus = (.99952, .00017, .00019, .00012), 53, 719, 65537
    warmup = 9
    profiles = ((.81, 2.38), (1.13, 1.66), (1.34, 2.09), (.95, 2.79))
    feed = dict(zip(COMMANDS, (-.33, .09, .37), strict=True))

    def initialize(self):
        self.profile = self.rng.randrange(len(self.profiles))
        self.concentrations = [self.profiles[self.profile]]
        self.credit = 0.

    @classmethod
    def advance(cls, states, command, age, changed):
        x, y = states
        supply = .98 + cls.feed.get(command, 0.) + .11 * sin(.17 * age)
        catalyst = 2.67 if changed else 2.21
        for _ in range(3):
            reaction = x * x * y - catalyst * x
            x, y = x + .035 * (supply + reaction - x), y - .035 * reaction
        return x, y

    @classmethod
    def errors(cls, states, age, changed, alternate):
        target = 1.06 + (-1. if alternate else 1.) * .39 * sin(.12 * (age + 4))
        return tuple((x - target) ** 2 + .035 * (y - 1.78) ** 2 for x, y in
                     (cls.advance(states, command, age, changed) for command in COMMANDS))

    def observe(self, regime, active):
        recoded = active and regime == 'observation'
        lag = 5 if recoded else 2
        x, y = self.concentrations[max(0, self.age - lag)]
        level = max(0, min(15, int(4 * (y if recoded else x))))
        return self.coded(16 * self.profile + level, regime, active)

    def update(self, command, regime, active):
        states = self.concentrations[-1]
        changed = active and regime == 'dynamics'
        if self.age >= self.warmup and command in COMMANDS:
            errors = self.errors(states, self.age, changed, active and regime == 'objective')
            self.credit += 1. - (errors[COMMANDS.index(command)] - min(errors)) / (max(errors) - min(errors) + .000001)
        self.concentrations.append(self.advance(states, command, self.age, changed))
        self.fault(command)

    def quality(self, _regime, _active):
        return self.credit / (self.horizon - 1 - self.warmup)

    @classmethod
    def remember(cls, word, memory, last, law):
        if memory is None:
            return 0, cls.profiles[word // 16]
        age, states = memory
        return age + 1, cls.advance(states, last, age, law == 'dynamics')

    @classmethod
    def expert(cls, _word, memory, law):
        age, states = memory
        errors = cls.errors(states, age, law == 'dynamics', law == 'objective')
        return COMMANDS[min(range(len(COMMANDS)), key=errors.__getitem__)]


class LatentForecast(DelayedChallenge):
    """Learn to combine censored noisy reports into probability forecasts."""

    horizon, baseline, ceiling = 139, .231, .981
    rates, scale, offset, modulus = (.99951, .00021, .00016, .00012), 17, 31, 257
    levels = .13, .5, .87
    warmup = 7

    def initialize(self):
        self.hidden = self.rng.getrandbits(1)
        self.prior, self.belief = .5, .5
        self.noise = tuple((self.rng.random(), self.rng.random(), self.rng.random(), self.rng.uniform(.973, 1.))
                           for _ in range(self.horizon))
        self.erasure, self.signal = self.noise[0][1:3]
        self.credit = 0.

    @staticmethod
    def transition(probability, changed):
        low, high = (.18, .96) if changed else (.07, .91)
        return low + (high - low) * probability

    @staticmethod
    def posterior(prior, word, recoded):
        if not word:
            return prior
        accurate = .73 if recoded else .87
        if word == 1:
            true, false = 1. - accurate, accurate
        else:
            true, false = accurate, 1. - accurate
        return prior * true / (prior * true + (1. - prior) * false)

    def emission(self, recoded):
        if self.erasure < (.48 if recoded else .32):
            return 0
        report = self.hidden ^ (self.signal > (.73 if recoded else .87))
        return 1 + report

    def observe(self, regime, active):
        return self.coded(self.emission(active and regime == 'observation'), regime, active)

    @classmethod
    def errors(cls, p, alternate):
        weight = 2.75 if alternate else 1.
        return tuple(weight * p * (1. - forecast) ** 2 + (1. - p) * forecast ** 2 for forecast in cls.levels)

    def update(self, command, regime, active):
        recoded = active and regime == 'observation'
        changed = active and regime == 'dynamics'
        self.belief = self.posterior(self.prior, self.emission(recoded), recoded)
        arrival, _, _, grade = self.noise[self.age]
        if self.age >= self.warmup and command in COMMANDS:
            errors = self.errors(self.belief, active and regime == 'objective')
            self.credit += grade * (max(errors) - errors[COMMANDS.index(command)]) / (max(errors) - min(errors))
        self.hidden = int(arrival < self.transition(float(self.hidden), changed))
        self.prior = self.transition(self.belief, changed)
        self.erasure, self.signal = self.noise[self.age + 1][1:3]
        self.fault(command)

    def quality(self, _regime, _active):
        return self.credit / (self.horizon - 1 - self.warmup)

    @classmethod
    def remember(cls, word, memory, _last, law):
        prior = .5 if memory is None else cls.transition(memory, law == 'dynamics')
        return cls.posterior(prior, word, law == 'observation')

    @classmethod
    def expert(cls, _word, memory, law):
        errors = cls.errors(memory, law == 'objective')
        return COMMANDS[min(range(len(COMMANDS)), key=errors.__getitem__)]


@cache
def path_state(task, profile, record, step):
    if not step:
        return task.initial(profile)
    prefix, event = divmod(record, 7)
    dynamics, choice = divmod(event - 1, len(COMMANDS))
    return task.transit(profile, step - 1, path_state(task, profile, prefix, step - 1), choice, bool(dynamics))


@cache
def payout_range(task, profile, state, step, dynamics, objective):
    if step == task.stages:
        payoff = task.payout(profile, state, objective)
        return payoff, payoff
    outcomes = [payout_range(task, profile, task.transit(profile, step, state, index, dynamics), step + 1,
                             dynamics, objective) for index in range(len(COMMANDS))]
    return min(low for low, _ in outcomes), max(high for _, high in outcomes)


class EndogenousDecisions(DelayedChallenge):
    """An action changes the state and determines when the next choice becomes possible."""

    stages, profiles, first = 6, tuple(range(5)), 8

    def initialize(self):
        self.profile = self.rng.choice(self.profiles)
        self.record = self.completed = 0
        self.ready = self.first + self.profile
        self.state = self.initial(self.profile)

    def observe(self, regime, active):
        record_range = 7 ** self.stages
        word = (self.profile * (self.stages + 1) + self.completed) * record_range + self.record
        return self.coded(2 * word + (self.age == self.ready), regime, active)

    def update(self, command, regime, active):
        if self.age == self.ready:
            self.ready = None
            if command in COMMANDS:
                choice = COMMANDS.index(command)
                dynamics = active and regime == 'dynamics'
                self.state = self.transit(self.profile, self.completed, self.state, choice, dynamics)
                self.record = 7 * self.record + 1 + choice + len(COMMANDS) * dynamics
                self.completed += 1
                if self.completed < self.stages:
                    self.ready = self.age + self.processing_gap(self.state)
        self.fault(command)

    def quality(self, regime, active):
        if self.completed != self.stages:
            return 0.
        task = type(self)
        objective = active and regime == 'objective'
        start = self.initial(self.profile)
        low, high = payout_range(task, self.profile, start, 0, active and regime == 'dynamics', objective)
        observed = self.payout(self.profile, self.state, objective)
        return max(0., min(1., (observed - low) / (high - low))) if high > low else 0.

    @classmethod
    def expert(cls, word, _memory, law):
        content, ready = divmod(word, 2)
        if not ready:
            return KEEP
        prefix, history = divmod(content, 7 ** cls.stages)
        profile, step = divmod(prefix, cls.stages + 1)
        state = path_state(cls, profile, history, step)
        dynamics, objective = law == 'dynamics', law == 'objective'
        returns = [payout_range(cls, profile, cls.transit(profile, step, state, index, dynamics), step + 1,
                                dynamics, objective)[1] for index in range(len(COMMANDS))]
        return COMMANDS[max(range(len(COMMANDS)), key=returns.__getitem__)]


@cache
def quoridor_game():
    import pyspiel

    return pyspiel.load_game('quoridor(board_size=5,wall_count=4)')


@lru_cache(maxsize=16384)
def quoridor_state(history):
    if not history:
        return quoridor_game().new_initial_state()
    return quoridor_state(history[:-1]).child(history[-1])


@lru_cache(maxsize=16384)
def geometry(history):
    if not history:
        return ((2, 4), (2, 0)), frozenset()
    earlier, action = history[:-1], history[-1]
    positions, blocked = geometry(earlier)
    state = quoridor_state(earlier)
    player = state.current_player()
    label = state.action_to_string(player, action)
    x, y = ord(label[0]) - ord('a'), int(label[1]) - 1
    if len(label) == 2:
        pawns = list(positions)
        pawns[player] = x, y
        return tuple(pawns), blocked
    if label[2] == 'h':
        edges = (((x, y), (x, y + 1)), ((x + 1, y), (x + 1, y + 1)))
    else:
        edges = (((x, y), (x + 1, y)), ((x, y + 1), (x + 1, y + 1)))
    return positions, blocked | frozenset(edges)


def distance(position, blocked, target):
    visited = {position}
    queue = deque([(position, 0)])
    while queue:
        (x, y), length = queue.popleft()
        if y == target:
            return length
        for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            neighbour = x + dx, y + dy
            edge = tuple(sorted(((x, y), neighbour)))
            if all(0 <= value < 5 for value in neighbour) and neighbour not in visited and edge not in blocked:
                visited.add(neighbour)
                queue.append((neighbour, length + 1))
    raise ValueError('native barrier placements must leave a path to the terminal row')


def native_choices(history, profile):
    state = quoridor_state(history)
    player = state.current_player()
    moves, walls = [], []
    for action in state.legal_actions():
        label = state.action_to_string(player, action)
        x, y = ord(label[0]) - ord('a'), int(label[1]) - 1
        (moves if len(label) == 2 else walls).append((action, x, y))
    positions, blocked = geometry(history)
    lateral = (profile + player) % 3 + 1
    ordered = sorted(moves, key=lambda move: (distance(move[1:], blocked, 4 * player), abs(move[1] - lateral), move[0]))
    forward, detour = ordered[0][0], ordered[-1][0]
    rx, ry = positions[1 - player]
    target = max(0, min(3, ry - (1 - player)))
    barrier = min(walls, key=lambda move: (abs(move[1] - rx) + 2 * abs(move[2] - target), move[0]))[0] if walls else forward
    return forward, detour, barrier


class Quoridor(EndogenousDecisions):
    """Use native legal pawn moves and walls to change both players' remaining paths."""

    horizon, baseline, ceiling = 121, .219, .969
    rates, scale, offset, modulus = (.99950, .00016, .00022, .00012), 47, 3463, 2147483647

    @staticmethod
    @cache
    def initial(profile):
        random = Random(f'quoridor-opening:{profile}')
        state = quoridor_game().new_initial_state()
        for _ in range(2 * (1 + profile % 2)):
            if state.is_terminal():
                break
            state.apply_action(random.choice(state.legal_actions()))
        return tuple(state.history()), 0, False

    @classmethod
    def transit(cls, profile, step, state, choice, changed):
        history, reserved, _ = state
        board = quoridor_state(history)
        if board.is_terminal():
            return state
        command = native_choices(history, profile)[choice]
        wall = len(board.action_to_string(0, command)) == 3
        history = (*history, command)
        if not quoridor_state(history).is_terminal():
            opponent = native_choices(history, profile + step)
            history = (*history, opponent[2 if changed and step % 2 == 0 else 0])
        return history, reserved + wall, wall

    @staticmethod
    def processing_gap(state):
        return 9 + 5 * state[-1]

    @staticmethod
    def payout(_profile, state, objective):
        history, placed, _ = state
        (first, second), blocked = geometry(history)
        advance = distance(first, blocked, 0)
        delay = distance(second, blocked, 4)
        outcome = quoridor_state(history).returns()[0]
        return 3. * delay - advance - .65 * placed if objective else 5. * outcome + .7 * delay - advance - .2 * placed


class WordRewriting(EndogenousDecisions):
    """Irreversibly reduce a weighted word with state-dependent processing time."""

    horizon, baseline, ceiling = 133, .234, .984
    rates, scale, offset, modulus = (.99950, .00019, .00016, .00015), 37, 5849, 2147483647
    stages = 7

    @staticmethod
    def initial(profile):
        random = Random(f'weighted-word-profile:{profile}')
        return tuple(random.randrange(5) for _ in range(10)), 0, 0

    @staticmethod
    def transit(_profile, step, state, choice, changed):
        word, work, _ = state
        index = (0, (len(word) - 2) // 2, len(word) - 2)[choice]
        left, right = word[index:index + 2]
        token = ((left + 3 * right if changed else 2 * left + right) + (step % 3)) % 5
        work += abs(left - right) + token
        return (*word[:index], token, *word[index + 2:]), work, token

    @staticmethod
    def processing_gap(state):
        return 6 + 2 * state[-1]

    @staticmethod
    def payout(profile, state, objective):
        word, work, _ = state
        target = tuple((profile + i * (2 if objective else 1)) % 5 for i in range(3))
        errors = sum(min((a - b) % 5, (b - a) % 5) for a, b in zip(word, target, strict=True))
        return (7. if word == target else 0.) - errors - .047 * work


TASKS = {OSCILLATOR: Brusselator, FORECAST: LatentForecast, QUORIDOR: Quoridor, REWRITE: WordRewriting,
         REFUSAL: WordRewriting}


def payout_check():
    for family, law in product(NOMINATIONS, REGIMES):
        task_type = TASKS[family]
        gains = []
        for draw in range(32):
            seed = f'matched-pressure-payout:{family}:{law}:{draw}'
            random = Random(seed)
            task = task_type(seed, law)
            task.reset(law, True, (0., 0.), (False, False))
            for age in range(task.horizon - 1):
                available = not isinstance(task, EndogenousDecisions) or age == task.ready
                _, payout, done = task.step(random.choice(COMMANDS) if available else KEEP, law, True)
                if done:
                    expected = task.baseline + PressureProcess.width * task.quality(law, True)
                    if not isclose(payout, expected, abs_tol=1e-12):
                        raise ValueError(f'{family} must deliver a graded terminal payoff')
                    gains.append((payout - task.baseline) / (task.ceiling - task.baseline))
                    break
        graded = sum(0. < gain < .999999 for gain in gains)
        if len(gains) != 32 or not graded:
            raise ValueError(f'{family} {law} must permit a positive suboptimal payoff')
        yield dict(family=family, law=law, draws=len(gains), mean_random_gain=mean(gains), graded=graded,
                   min_gain=min(gains), max_gain=max(gains))
