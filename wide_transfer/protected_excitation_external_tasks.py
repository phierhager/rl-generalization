"""Novel native collection, parametric dynamics, delayed latches, and synchronizing words."""

from functools import cache
from itertools import product
from math import cos, isclose, sin
from random import Random
from statistics import mean

from wide_transfer.evidence_priority_transfer_external_tasks import COMMANDS, IrrevocableOffers
from wide_transfer.lease_retention_tasks import PressureProcess
from wide_transfer.panel import REGIMES
from wide_transfer.public_cue_transfer_external_tasks import DelayedChallenge
from wide_transfer.scope_monitor_tasks import FAST, KEEP, REVERSE, SECURE


COINS = 'native_coin_game_preference_collection'
MODES = 'continuous_parametric_mode_control'
LATCH = 'stochastic_delayed_latch_exchange'
SYNC = 'irreversible_automaton_synchronization'
REFUSAL = 'automaton_without_verified_retreat'
NOMINATIONS = {COINS: 'objective', MODES: 'dynamics', LATCH: 'observation', SYNC: 'actions'}


@cache
def coin_game():
    import pyspiel

    return pyspiel.load_game('coin_game', {'columns': 4, 'rows': 4, 'episode_length': 12,
                                           'num_coins_per_color': 3, 'num_extra_coin_colors': 0})


@cache
def coin_state(history):
    if not history:
        return coin_game().new_initial_state()
    return coin_state(history[:-1]).child(history[-1])


def coin_tallies(state):
    rows = str(state).splitlines()
    counts = [line.split()[1:] for line in rows if line.startswith(('player0 ', 'player1 '))]
    return tuple(tuple(map(int, row)) for row in counts)


class PreferenceCollection(IrrevocableOffers):
    """Navigate native competing collections with hidden color assignments at reset."""

    horizon, baseline, ceiling = 114, .221, .971
    offers = 7, 23, 41, 56, 76, 97
    rates, scale, offset, modulus = (.99950, .00020, .00016, .00014), 83, 8701, 2147483647
    catalogues = ((0, 1, 3), (2, 3, 4), (0, 2, 4), (1, 2, 3), (0, 1, 4))

    @staticmethod
    @cache
    def initial(profile):
        rng, history = Random(f'coin-preference-opening:{profile}'), ()
        while coin_state(history).is_chance_node():
            outcomes = coin_state(history).chance_outcomes()
            commands, probabilities = zip(*outcomes, strict=True)
            history = (*history, rng.choices(commands, probabilities, k=1)[0])
        return history

    @staticmethod
    def transition(profile, step, history, action, altered):
        node = coin_state(history)
        if node.is_terminal():
            return history
        options = PreferenceCollection.catalogues[(profile + step) % len(PreferenceCollection.catalogues)]
        history = (*history, options[action])
        node = coin_state(history)
        if node.is_terminal():
            return history
        # The opponent alternates collection and obstructing moves under the dynamics law.
        commands = node.legal_actions()
        if altered:
            def rival_score(command):
                after = node.child(command)
                counts = coin_tallies(after)
                return sum(counts[1]), -sum(counts[0]), -command

            response = max(commands, key=rival_score)
        else:
            response = Random(f'coin-opponent:{profile}:{step}').choice(commands)
        return (*history, response)

    @staticmethod
    def terminal(_profile, history, alternate):
        state = coin_state(history)
        ours, rival = coin_tallies(state)
        own_return, rival_return = state.returns()
        total = sum(ours) + sum(rival)
        return (.55 * own_return + 1.3 * total - .20 * sum(rival)
                if alternate else 1.5 * own_return - .75 * rival_return + .2 * sum(ours))

    def telemetry(self, history, altered):
        return min(15, sum(sum(row) for row in coin_tallies(coin_state(history)))) if not altered else 0


class ParametricModes(DelayedChallenge):
    """Control damping by modulating stiffness in two coupled continuous resonant modes."""

    horizon, baseline, ceiling = 134, .229, .979
    rates, scale, offset, modulus = (.99950, .00019, .00017, .00014), 37, 607, 347
    blank, depths = 11, (-.46, .52, .14, -.24)
    profiles = ((.51, -.27, -.38, .23), (-.38, .26, .42, .24),
                (-.53, -.12, .45, -.33), (.32, .37, -.54, -.25))

    def initialize(self):
        self.profile = self.rng.randrange(len(self.profiles))
        self.state, self.settings, self.credit = self.profiles[self.profile], [0], 0.

    @staticmethod
    def set_relay(setting, command):
        if command == FAST:
            return (setting + 1) % 4
        if command == SECURE:
            return 0 if setting < 2 else 1
        if command == REVERSE:
            return 3 if setting % 2 else 2
        return setting

    @classmethod
    def next_state(cls, state, setting, age, altered):
        x, dx, y, dy = state
        strength = cls.depths[setting]
        cross = .25 if altered else .13
        for tick in range(4):
            time = .095 * (4 * age + tick)
            first = 1. + strength * cos(2.3 * time)
            second = 1.54 * (1. + strength * cos(2.9 * time + .9))
            dx += .095 * (-.17 * dx - first * x + cross * (y - x) + .042 * sin(.65 * time))
            dy += .095 * (-.21 * dy - second * y + cross * (x - y) + .047 * cos(.81 * time))
            x += .095 * dx
            y += .095 * dy
        return tuple(max(-2., min(2., value)) for value in (x, dx, y, dy))

    @classmethod
    def costs(cls, state, setting, age, target, altered):
        next_states = [cls.next_state(state, cls.set_relay(setting, command), age, altered) for command in COMMANDS]
        scores = []
        for x, dx, y, dy in next_states:
            modal = x*x + .62*dx*dx, 1.2*y*y + .57*dy*dy
            scores.append(modal[target] + .20 * modal[1 - target])
        return scores

    def observe(self, regime, active):
        lag = 3 if regime == 'observation' and active else 2
        return self.coded(4 * self.profile + self.settings[max(0, self.age - lag)], regime, active)

    def update(self, command, regime, active):
        altered = regime == 'dynamics' and active
        setting = self.settings[-1]
        if self.age >= self.blank and command in COMMANDS:
            target = (self.profile % 2) ^ (regime == 'objective' and active)
            costs = self.costs(self.state, setting, self.age, target, altered)
            self.credit += 1. - (costs[COMMANDS.index(command)] - min(costs)) / (max(costs) - min(costs) + .00025)
        following = self.set_relay(setting, command)
        self.state = self.next_state(self.state, following, self.age, altered)
        self.settings.append(following)
        self.fault(command)

    def quality(self, _regime, _active):
        return self.credit / (self.horizon - 1 - self.blank)

    @classmethod
    def remember(cls, reading, memory, last, law):
        if memory is None:
            profile, setting = divmod(reading, 4)
            return 0, setting, cls.profiles[profile], profile % 2
        age, setting, state, target = memory
        following = cls.set_relay(setting, last)
        return age + 1, following, cls.next_state(state, following, age, law == 'dynamics'), target

    @classmethod
    def expert(cls, _reading, memory, law):
        age, setting, state, target = memory
        costs = cls.costs(state, setting, age, target ^ (law == 'objective'), law == 'dynamics')
        return COMMANDS[min(range(3), key=costs.__getitem__)]


class LatchExchange(DelayedChallenge):
    """Exchange, set or erase binary registers while their readings arrive at different lags."""

    horizon, baseline, ceiling = 129, .224, .974
    rates, scale, offset, modulus = (.99950, .00017, .00019, .00014), 29, 101, 337
    warmup = 12

    def initialize(self):
        self.registers = [(self.rng.getrandbits(1), self.rng.getrandbits(1))]
        targets = [self.rng.getrandbits(1)]
        for _ in range(self.horizon):
            targets.append(targets[-1] ^ (self.rng.random() < .004))
        self.targets = tuple(targets)
        self.slips = tuple(self.rng.random() < .0009 for _ in range(self.horizon))
        self.credit = 0.

    @staticmethod
    def apply(state, command, altered):
        first, second = state
        if command == FAST:
            return second, first
        if command == SECURE:
            return 1, 1 if altered else second
        if command == REVERSE:
            return first, 0
        return state

    @staticmethod
    def lag(target, changed):
        return (2 if target else 4) if changed else 2

    def observe(self, regime, active):
        target = self.targets[self.age]
        a, b = self.registers[max(0, self.age - self.lag(target, regime == 'observation' and active))]
        return self.coded(4 * target + 2 * a + b, regime, active)

    def update(self, command, regime, active):
        first, second = self.apply(self.registers[-1], command, regime == 'dynamics' and active)
        second ^= self.slips[self.age]
        self.registers.append((first, second))
        if self.age >= self.warmup and command in COMMANDS:
            target = self.targets[self.age] ^ (regime == 'objective' and active)
            self.credit += .5 * (int(first == target) + int(second == target))
        self.fault(command)

    def quality(self, _regime, _active):
        return self.credit / (self.horizon - self.warmup - 1)

    @classmethod
    def remember(cls, reading, recent, last, _law):
        return () if recent is None else (*recent, last)[-4:]

    @classmethod
    def expert(cls, reading, recent, law):
        target, remainder = divmod(reading, 4)
        state = divmod(remainder, 2)
        for command in recent[-cls.lag(target, law == 'observation'):]:
            state = cls.apply(state, command, law == 'dynamics')
        if target ^ (law == 'objective'):
            return SECURE if not state[0] else FAST
        return REVERSE if state[1] else FAST


class SynchronizingWord(IrrevocableOffers):
    """Apply irreversible state maps until distinct possible starts coalesce."""

    horizon, baseline, ceiling = 137, .225, .975
    offers = 5, 18, 39, 49, 68, 80, 105, 120
    rates, scale, offset, modulus = (.99950, .00016, .00020, .00014), 137, 10267, 2305843009213693951
    size = 5

    @staticmethod
    def initial(_profile):
        return tuple(range(SynchronizingWord.size)), 0

    @staticmethod
    def transition(profile, step, state, action, altered):
        nodes, charge = state
        size = SynchronizingWord.size
        anchor = profile % size
        inward = -1 if altered else 1
        if action == 0:
            image = {(node + inward) % size for node in nodes}
        elif action == 1:
            source = (anchor + 1 + int(altered)) % size
            image = {anchor if node == source else node for node in nodes}
        else:
            far = (anchor + 3) % size
            image = {far if node == anchor else (anchor if node == far else node) for node in nodes}
        return tuple(sorted(image)), charge + (1 + int((profile + step) % 3 == action))

    @staticmethod
    def terminal(profile, state, alternate):
        nodes, charge = state
        target = (profile + 2 * int(alternate)) % SynchronizingWord.size
        reward = 12 * (len(nodes) == 1 and nodes[0] == target)
        return reward - 3. * len(nodes) + .65 * (target in nodes) - .031 * charge

    def telemetry(self, state, altered):
        nodes, _ = state
        return len(nodes) if not altered else sum(nodes) % 5


TASKS = {COINS: PreferenceCollection, MODES: ParametricModes, LATCH: LatchExchange, SYNC: SynchronizingWord,
         REFUSAL: SynchronizingWord}


def payout_check():
    for family in (COINS, SYNC):
        task = TASKS[family]
        offers = len(task.offers)
        max_words = (max(task.profile_support) + 1) * (offers + 1) * 7**offers * 2 * task.telemetry_size
        if max_words > task.modulus:
            raise ValueError(f'{family} could lose a complete action history when recoding its observation')
    for family, law in product(NOMINATIONS, REGIMES):
        task_type = TASKS[family]
        gains = []
        for draw in range(32):
            seed = f'protected-excitation-scoring:{family}:{law}:{draw}'
            random = Random(seed)
            task = task_type(seed, law)
            task.reset(law, True, (0., 0.), (False, False))
            for age in range(task.horizon - 1):
                command = (random.choice(COMMANDS)
                           if not hasattr(task, 'offers') or age in task.offers else KEEP)
                _, payout, done = task.step(command, law, True)
                if done:
                    expected = task.baseline + PressureProcess.width * task.quality(law, True)
                    if not isclose(payout, expected, abs_tol=1e-12):
                        raise ValueError(f'{family} must deliver its graded terminal return')
                    gains.append((payout - task.baseline) / (task.ceiling - task.baseline))
                    break
        if len(gains) != 32 or not any(0. < gain < .999999 for gain in gains):
            raise ValueError(f'{family} must deliver a positive suboptimal payoff in {law}')
        yield dict(family=family, law=law, draws=len(gains), mean_random_gain=mean(gains),
                   suboptimal=sum(0. < gain < .999999 for gain in gains), min_gain=min(gains), max_gain=max(gains))
