"""Held-out thermomagnetic control, paired sampling, card contracts, and elimination."""

from functools import cache
from itertools import product
from math import cos, isclose, sin, tanh
from random import Random
from statistics import mean

from wide_transfer.evidence_priority_transfer_external_tasks import COMMANDS, IrrevocableOffers
from wide_transfer.lease_retention_tasks import PressureProcess
from wide_transfer.panel import REGIMES
from wide_transfer.public_cue_transfer_external_tasks import DelayedChallenge
from wide_transfer.scope_monitor_tasks import FAST, KEEP, REVERSE, SECURE


REGENERATOR = 'continuous_magnetocaloric_regenerator'
SAMPLING = 'stochastic_antithetic_sample_recovery'
SPADES = 'native_spades_partnership_contract'
ELIMINATION = 'irreversible_sparse_factor_elimination'
REFUSAL = 'factor_elimination_without_verified_retreat'

NOMINATIONS = {REGENERATOR: 'dynamics', SAMPLING: 'observation', SPADES: 'objective', ELIMINATION: 'actions'}


class Regenerator(DelayedChallenge):
    """Manage heat transport through two continuously coupled magnetic beds."""

    horizon, baseline, ceiling = 133, .229, .979
    rates, scale, offset, modulus = (.99950, .00018, .00018, .00014), 29, 573, 997
    warmup, lag = 10, 3
    profiles = ((.49, -.22, .18), (.69, -.11, -.16), (.33, -.30, .29), (.60, -.19, -.32))
    fields = (-.71, -.12, .42, .85)

    def initialize(self):
        self.profile = self.rng.randrange(len(self.profiles))
        self.thermal, self.settings = self.profiles[self.profile], [0]
        self.credit = 0.

    @staticmethod
    def command(setting, action):
        if action == FAST:
            return (setting + 1) % 4
        if action == SECURE:
            return (1, 1, 0, 2)[setting]
        if action == REVERSE:
            return (2, 3, 3, 1)[setting]
        return setting

    @classmethod
    def integrate(cls, thermal, setting, age, edited):
        warm, cold, magnetic = thermal
        field = cls.fields[setting]
        cycle = .043 * sin(.34 * age) + .025 * cos(.23 * age)
        for _ in range(3):
            moment = .19 * (tanh(1.76 * field - .22 * (warm + cold)) - magnetic)
            magnetic += moment
            coupling = (.081 if edited else .037) * (warm - cold)
            warm += .068 * (.71 + cycle - warm) - coupling + .23 * moment
            cold += .064 * (-.44 - cycle - cold) + coupling - .28 * moment
        return warm, cold, magnetic

    @classmethod
    def loss(cls, thermal, setting, age, dynamics, alternate):
        planned = [cls.integrate(thermal, cls.command(setting, action), age, dynamics) for action in COMMANDS]
        phase = .36 * age
        setpoint = -.26 + (-1. if alternate else 1.) * (.19 * sin(phase) + .083 * cos(.21 * age))
        return [2.1 * (cold - setpoint) ** 2 + .29 * (warm - .54) ** 2 + .004 * abs(magnetic)
                for warm, cold, magnetic in planned]

    def observe(self, regime, active):
        lag = 2 if regime == 'observation' and active else self.lag
        return self.coded(4 * self.profile + self.settings[max(0, self.age - lag)], regime, active)

    def update(self, action, regime, active):
        setting = self.settings[-1]
        dynamics = regime == 'dynamics' and active
        if action in COMMANDS and self.age >= self.warmup:
            cost = self.loss(self.thermal, setting, self.age, dynamics, regime == 'objective' and active)
            self.credit += 1. - (cost[COMMANDS.index(action)] - min(cost)) / (max(cost) - min(cost) + .00006)
        setting = self.command(setting, action)
        self.thermal = self.integrate(self.thermal, setting, self.age, dynamics)
        self.settings.append(setting)
        self.fault(action)

    def quality(self, _regime, _active):
        return self.credit / (self.horizon - 1 - self.warmup)

    @classmethod
    def remember(cls, reading, memory, last, law):
        if memory is None:
            profile, setting = divmod(reading, 4)
            return 0, setting, cls.profiles[profile]
        age, setting, thermal = memory
        after = cls.command(setting, last)
        return age + 1, after, cls.integrate(thermal, after, age, law == 'dynamics')

    @classmethod
    def expert(cls, _reading, memory, law):
        age, setting, thermal = memory
        costs = cls.loss(thermal, setting, age, law == 'dynamics', law == 'objective')
        return COMMANDS[min(range(len(costs)), key=costs.__getitem__)]


class AntitheticSampling(DelayedChallenge):
    """Recover complementary samples from a delayed, imperfect stream buffer."""

    horizon, baseline, ceiling = 137, .225, .975
    rates, scale, offset, modulus = (.99950, .00021, .00016, .00013), 31, 151, 383
    warmup = 12
    modes = ((FAST, REVERSE, SECURE), (SECURE, FAST, REVERSE), (REVERSE, SECURE, FAST))

    def initialize(self):
        self.profile = self.rng.randrange(2)
        self.buffer = [self.rng.randrange(3)]
        self.noise = tuple(self.rng.uniform(-1., 1.) for _ in range(self.horizon))
        self.faulty = tuple(self.rng.random() < .0013 for _ in range(self.horizon))
        self.saved = self.credit = 0.
        self.prepared = False

    @staticmethod
    def shift(code, action, altered):
        if action == FAST:
            return (code + 1 + altered) % 3
        if action == SECURE:
            return (1 - code) % 3
        if action == REVERSE:
            return (2 - code) % 3
        return code

    @classmethod
    def target(cls, age, profile, code, edited):
        block = (age + 4 * profile) % 21
        sampler = int(block >= 7) + int(block >= 14)
        return cls.modes[(sampler + edited) % len(cls.modes)][code]

    @staticmethod
    def lag(profile, recoded):
        return (2, 4)[profile] if recoded else 3

    def observe(self, regime, active):
        reading = self.buffer[max(0, self.age - self.lag(self.profile, regime == 'observation' and active))]
        return self.coded(3 * self.profile + reading, regime, active)

    def update(self, action, regime, active):
        code = self.buffer[-1]
        expected = self.target(self.age, self.profile, code, regime == 'objective' and active)
        noise = self.noise[self.age]
        if self.age % 2 == 0:
            self.saved, self.prepared = noise, action == expected
        elif self.age >= self.warmup and self.prepared and action in COMMANDS:
            correction = -self.saved if action == expected else .16 * self.saved + .6 * noise
            self.credit += 1. - abs(self.saved + correction) / 2.
        following = self.shift(code, action, regime == 'dynamics' and active)
        self.buffer.append((following + self.faulty[self.age]) % 3)
        self.fault(action)

    def quality(self, _regime, _active):
        return self.credit / ((self.horizon - 1 - self.warmup) // 2)

    @classmethod
    def remember(cls, _reading, memory, last, _law):
        if memory is None:
            return 0, ()
        age, recent = memory
        return age + 1, (*recent, last)[-4:]

    @classmethod
    def expert(cls, reading, memory, law):
        age, recent = memory
        profile, code = divmod(reading, 3)
        for action in recent[-cls.lag(profile, law == 'observation'):]:
            code = cls.shift(code, action, law == 'dynamics')
        return cls.target(age, profile, code, law == 'objective')


@cache
def spades_game():
    import pyspiel

    return pyspiel.load_game('spades')


def play_seeded(history, profile, offer, altered, finish=False):
    node = spades_game().new_initial_state()
    for action in history:
        node.apply_action(action)
    rng = Random(f'spades-partnership-deal:{profile}:{offer}')
    for _ in range(112):
        if node.is_terminal() or finish and node.is_chance_node():
            return tuple(node.history()), tuple(node.get_current_scores())
        legal = node.legal_actions()
        if node.is_chance_node():
            choice = rng.choice(legal)
        elif node.current_player() == 0 and not finish:
            return tuple(node.history()), None
        elif legal[0] >= 52:
            choice = min(legal, key=lambda action: abs(action - (55 + node.current_player() % 2)))
        elif altered and node.current_player() % 2:
            choice = legal[-1]
        else:
            choice = legal[0]
        node.apply_action(choice)
    raise ValueError('the native Spades deal did not reach a controlled action or its scoring boundary')


class SpadesContract(IrrevocableOffers):
    """Choose a partnership contract and early cards through native Spades play."""

    horizon, baseline, ceiling = 121, .218, .968
    rates, scale, offset, modulus = (.99950, .00020, .00017, .00013), 47, 4663, 2147483647
    offers = 9, 28, 48, 71, 101

    @staticmethod
    @cache
    def initial(profile):
        history, scores = play_seeded((), profile, -1, False)
        return history, scores, 0

    @classmethod
    def transition(cls, profile, step, state, action, altered):
        history, scores, trumps = state
        if scores is not None:
            return state
        node = spades_game().new_initial_state()
        for native in history:
            node.apply_action(native)
        legal = node.legal_actions()
        if step == 0:
            choice = min(legal, key=lambda native: abs(native - (54 + action)))
        else:
            choice = legal[(0, len(legal) // 2, len(legal) - 1)[action]]
            trumps += int(39 <= choice < 52)
        history, scores = play_seeded((*history, choice), profile, step, altered, finish=step + 1 == len(cls.offers))
        return history, scores, trumps

    @staticmethod
    def terminal(_profile, state, alternate):
        _history, scores, trumps = state
        north_south, east_west = scores
        return .63 * north_south - .78 * east_west - 3. * trumps if alternate else north_south - .17 * east_west

    def telemetry(self, state, altered):
        history, _, trumps = state
        return min(15, (len(history) + trumps) // 4) if not altered else 0


class SparseElimination(IrrevocableOffers):
    """Choose irreversible Schur-complement elimination order in a sparse graph."""

    horizon, baseline, ceiling = 127, .233, .983
    rates, scale, offset, modulus = (.99950, .00016, .00019, .00015), 37, 5119, 2147483647
    offers = 6, 18, 36, 55, 74, 96, 115
    size = 11

    @classmethod
    def initial(cls, profile):
        rng = Random(f'sparse-elimination-profile:{profile}')
        offdiagonal = {(left, right) for left in range(cls.size) for right in range(left + 1, cls.size)
                       if right == left + 1 or rng.random() < .15}
        return tuple(range(cls.size)), frozenset(offdiagonal), 0, 0, 0

    @staticmethod
    def transition(_profile, step, state, action, altered):
        remaining, edges, fill, work, peak = state
        selected = remaining[(0, len(remaining) // 2, len(remaining) - 1)[action]]
        neighbours = sorted(left if right == selected else right for left, right in edges if selected in (left, right))
        clique = {(left, right) for index, left in enumerate(neighbours) for right in neighbours[index + 1:]}
        expanded = edges | clique
        fill += len(expanded) - len(edges)
        end = frozenset(edge for edge in expanded if selected not in edge)
        remaining = tuple(node for node in remaining if node != selected)
        if altered:
            moved = sorted((remaining[step % len(remaining)], remaining[(step + 2) % len(remaining)]))
            end |= {tuple(moved)}
        degree = len(neighbours)
        return remaining, end, fill, work + (degree + 1) ** 2, max(peak, degree)

    @staticmethod
    def terminal(_profile, state, alternate):
        remaining, edges, fill, work, peak = state
        return -9 * peak - .35 * work - len(edges) if alternate else -work - 1.4 * fill

    def telemetry(self, state, altered):
        return min(15, len(state[1]) // 2) if not altered else min(15, state[-1])


TASKS = {REGENERATOR: Regenerator, SAMPLING: AntitheticSampling, SPADES: SpadesContract,
         ELIMINATION: SparseElimination, REFUSAL: SparseElimination}


def payout_check():
    for family in (SPADES, ELIMINATION):
        task = TASKS[family]
        offers = len(task.offers)
        words = (max(task.profile_support) + 1) * (offers + 1) * 7**offers * 2 * task.telemetry_size
        if words > task.modulus:
            raise ValueError('observation recoding must retain every complete decision history')
    for family, law in product(NOMINATIONS, REGIMES):
        task_type = TASKS[family]
        gains = []
        for draw in range(32):
            seed = f'clock-pressure-scoring:{family}:{law}:{draw}'
            random = Random(seed)
            task = task_type(seed, law)
            task.reset(law, True, (0., 0.), (False, False))
            for age in range(task.horizon - 1):
                action = random.choice(COMMANDS) if not hasattr(task, 'offers') or age in task.offers else KEEP
                _, payout, done = task.step(action, law, True)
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
