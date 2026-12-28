"""External tests on frozen delay identification and terminal-return fitting."""

from functools import cache
from itertools import product
from math import isclose
from random import Random
from statistics import mean

from wide_transfer.evidence_priority_transfer_external_tasks import COMMANDS, IrrevocableOffers
from wide_transfer.lease_retention_tasks import PressureProcess
from wide_transfer.panel import REGIMES
from wide_transfer.public_cue_transfer_external_tasks import DelayedChallenge
from wide_transfer.scope_monitor_tasks import FAST, KEEP, REVERSE, SECURE


JET = 'continuous_fluidic_jet_division'
SYNDROME = 'stochastic_streaming_syndrome_alignment'
PIGMENT = 'irreversible_pigment_binding_hidden_delay'
GIN = 'native_gin_rummy_meld_formation'
REFUSAL = 'pigment_binding_without_verified_retreat'

NOMINATIONS = {JET: 'observation', SYNDROME: 'dynamics', PIGMENT: 'actions', GIN: 'objective'}
NO_CONTEXT = frozenset((PIGMENT,))


class FluidicDivision(DelayedChallenge):
    """Feed two continuous collection chambers through an asymmetric fluidic divider."""

    horizon, baseline, ceiling = 131, .227, .977
    rates, scale, offset, modulus = (.99950, .00018, .00018, .00014), 19, 301, 343
    blank = 10
    positions = (-.83, -.22, .31, .91)
    priority = ((FAST, SECURE, REVERSE, FAST), (REVERSE, FAST, SECURE, REVERSE))

    def initialize(self):
        self.jet = [self.rng.randrange(4)]
        self.geometry = [self.rng.getrandbits(1)]
        for _ in range(self.horizon):
            self.geometry.append(self.geometry[-1] ^ (self.rng.random() < .013))
        self.disturbance = [self.rng.uniform(.994, 1.) for _ in range(self.horizon)]
        self.left = self.right = self.credit = 0.

    @staticmethod
    def move(position, command, altered):
        if command == FAST:
            return (position + (3 if altered else 1)) % 4
        if command == SECURE:
            return (0, 0, 1, 2)[position]
        if command == REVERSE:
            return (1, 3, 3, 2)[position]
        return position

    @staticmethod
    def lag(geometry, recoded):
        return (2, 4)[geometry] if recoded else 3

    def observe(self, regime, active):
        geometry = self.geometry[self.age]
        lag = self.lag(geometry, regime == 'observation' and active)
        return self.coded(4 * geometry + self.jet[max(0, self.age - lag)], regime, active)

    def update(self, command, regime, active):
        geometry, position = self.geometry[self.age], self.jet[-1]
        edited = regime == 'objective' and active
        altered = regime == 'dynamics' and active
        following = self.move(position, command, altered)
        desired = self.move(position, self.priority[geometry ^ edited][position], altered)
        left_fraction = .5 + .46 * self.positions[following]
        self.left = .78 * self.left + left_fraction
        self.right = .83 * self.right + (1. - left_fraction) * (1. + .08 * self.left)
        if self.age >= self.blank and command in COMMANDS:
            # Continuous discharge and switching effort both affect useful collection.
            alignment = 1. - .48 * abs(self.positions[following] - self.positions[desired])
            efficiency = 1. if command == self.priority[geometry ^ edited][position] else .34
            discharge = 1. - .002 * abs(self.left - self.right)
            self.credit += alignment * efficiency * discharge * self.disturbance[self.age]
        self.jet.append(following)
        self.fault(command)

    def quality(self, _regime, _active):
        return self.credit / (self.horizon - 1 - self.blank)

    @classmethod
    def remember(cls, _reading, recent, last, _law):
        return () if recent is None else (*recent, last)[-4:]

    @classmethod
    def expert(cls, reading, recent, law):
        geometry, position = divmod(reading, 4)
        for command in recent[-cls.lag(geometry, law == 'observation'):]:
            position = cls.move(position, command, law == 'dynamics')
        return cls.priority[geometry ^ (law == 'objective')][position]


class StreamingSyndrome(DelayedChallenge):
    """Maintain an affine check symbol for a framed stream with rare symbol faults."""

    horizon, baseline, ceiling = 134, .226, .976
    rates, scale, offset, modulus = (.99950, .00018, .00019, .00013), 31, 179, 257
    blank, group = 13, 12
    ideal = ((FAST, REVERSE, SECURE, FAST, REVERSE), (SECURE, FAST, REVERSE, SECURE, FAST))

    def initialize(self):
        self.symbol = [self.rng.randrange(5)]
        self.mode = [self.rng.getrandbits(1)]
        for _ in range(self.horizon):
            self.mode.append(self.mode[-1] ^ (self.rng.random() < .009))
        self.errors = [self.rng.random() < .001 for _ in range(self.horizon)]
        self.gain = self.credit = 0.

    @staticmethod
    def move(symbol, command, altered):
        if command == FAST:
            return (symbol + 1 + altered) % 5
        if command == SECURE:
            return (2 * symbol + 1) % 5
        if command == REVERSE:
            return (4 - symbol) % 5
        return symbol

    @staticmethod
    def lag(mode, altered):
        return (1, 4)[mode] if altered else 2

    def observe(self, regime, active):
        mode = self.mode[self.age]
        lag = self.lag(mode, regime == 'dynamics' and active)
        return self.coded(5 * mode + self.symbol[max(0, self.age - lag)], regime, active)

    def update(self, command, regime, active):
        current, mode = self.symbol[-1], self.mode[self.age]
        altered = regime == 'dynamics' and active
        self.symbol.append((self.move(current, command, altered) + self.errors[self.age]) % 5)
        if self.age >= self.blank:
            expected = self.ideal[mode ^ (regime == 'objective' and active)][current]
            self.gain += int(command == expected)
            if (self.age - self.blank + 1) % self.group == 0:
                self.credit += (self.gain / self.group) ** 1.6
                self.gain = 0.
        self.fault(command)

    def quality(self, _regime, _active):
        return self.credit / ((self.horizon - 1 - self.blank) // self.group)

    @classmethod
    def remember(cls, _reading, recent, last, _law):
        return () if recent is None else (*recent, last)[-4:]

    @classmethod
    def expert(cls, reading, recent, law):
        mode, symbol = divmod(reading, 5)
        altered = law == 'dynamics'
        for command in recent[-cls.lag(mode, altered):]:
            symbol = cls.move(symbol, command, altered)
        return cls.ideal[mode ^ (law == 'objective')][symbol]


class PigmentBinding(DelayedChallenge):
    """Irreversibly bind layers into a batch with no advance cue for inspection latency."""

    rounds, period = 8, 15
    horizon, baseline, ceiling = rounds * period + 1, .223, .973
    rates, scale, offset, modulus = (.99950, .00020, .00016, .00014), 23, 193, 331
    offsets = {KEEP: 0, FAST: 2, SECURE: 3, REVERSE: 1}

    def initialize(self):
        self.layers = [self.rng.randrange(4)]
        self.arrivals = tuple(self.rng.randrange(4) for _ in range(self.rounds))
        self.lags = tuple(self.rng.choice((1, 4)) for _ in range(self.horizon))
        self.weights = tuple(self.rng.uniform(.989, 1.) for _ in range(self.rounds))
        self.bound = self.credit = 0.

    def observe(self, regime, active):
        cycle = min(self.rounds - 1, self.age // self.period)
        recent = self.layers[max(0, self.age - self.lags[self.age])]
        return self.coded(4 * self.arrivals[cycle] + recent, regime, active)

    def update(self, command, regime, active):
        cycle, age = divmod(self.age, self.period)
        layer = self.layers[-1]
        if age == 0:
            layer = (self.arrivals[cycle] + 1) % 4
        if age < 8 and command != KEEP:
            amount = self.offsets[command]
            if regime == 'dynamics' and active and command == FAST:
                amount = 1
            layer = (layer + amount) % 4
        if age == self.period - 1:
            target = (self.arrivals[cycle] + 2 * (regime == 'objective' and active)) % 4
            if command == FAST:
                self.bound += 1.
                self.credit += self.weights[cycle] * (1. if layer == target else .19)
        self.layers.append(layer)
        self.fault(command)

    def quality(self, _regime, _active):
        return self.credit / self.rounds * (.75 + .25 * self.bound / self.rounds)

    @classmethod
    def remember(cls, _reading, age, _last, _law):
        return 0 if age is None else (age + 1) % cls.period

    @classmethod
    def expert(cls, _reading, age, law):
        if age == 0:
            return REVERSE if law == 'objective' else SECURE
        return FAST if age == cls.period - 1 else KEEP


@cache
def gin_game():
    import pyspiel

    return pyspiel.load_game('gin_rummy')


@cache
def gin_state(history):
    if not history:
        return gin_game().new_initial_state()
    return gin_state(history[:-1]).child(history[-1])


@cache
def advance_gin(history, profile, offer, edited):
    random = Random(f'gin-meld-deal:{profile}:{offer}')
    for _ in range(40):
        node = gin_state(history)
        if node.is_terminal():
            return history
        legal = node.legal_actions()
        if node.is_chance_node():
            action = random.choice(legal)
        elif node.current_phase().name == 'DISCARD':
            if node.current_player() == 0:
                return history
            discards = [command for command in legal if command < 52]
            action = discards[0 if edited else -1]
        elif 53 in legal:
            action = 53
        elif 52 in legal:
            action = 52
        else:
            action = legal[0]
        history = (*history, action)
    raise ValueError('native gin hand did not reach a discard within its event limit')


class GinMelds(IrrevocableOffers):
    """Optimize native hand development over restricted legal discard choices."""

    horizon, baseline, ceiling = 119, .221, .971
    rates, scale, offset, modulus = (.99950, .00018, .00018, .00014), 83, 5687, 2147483647
    offers = 8, 24, 42, 54, 77, 104

    @staticmethod
    def initial(profile):
        return advance_gin((), profile, -1, False), 0

    @classmethod
    def transition(cls, profile, step, state, action, altered):
        history, discarded = state
        node = gin_state(history)
        if node.is_terminal():
            return state
        legal = [command for command in node.legal_actions() if command < 52]
        command = legal[(0, len(legal) // 2, len(legal) - 1)[action]]
        history = (*history, command)
        if step + 1 < len(cls.offers):
            history = advance_gin(history, profile, step, altered)
        return history, discarded + command % 13 + 1

    @staticmethod
    def terminal(_profile, state, alternate):
        history, discarded = state
        deadwood = gin_state(history).deadwood()[0]
        return -.5 * deadwood + .8 * discarded if alternate else -deadwood

    def telemetry(self, state, altered):
        if altered:
            return 0
        deadwood = gin_state(state[0]).deadwood()[0]
        return min(15, deadwood // 7)


TASKS = {JET: FluidicDivision, SYNDROME: StreamingSyndrome, PIGMENT: PigmentBinding,
         GIN: GinMelds, REFUSAL: PigmentBinding}


def payout_check():
    task = GinMelds
    words = (max(task.profile_support) + 1) * (len(task.offers) + 1) * 7**len(task.offers) * 2 * task.telemetry_size
    if words > task.modulus:
        raise ValueError('native hand history must remain identifiable after observation recoding')
    for family, law in product(NOMINATIONS, REGIMES):
        task_type = TASKS[family]
        gains = []
        for draw in range(32):
            seed = f'contextual-delay-scoring:{family}:{law}:{draw}'
            random = Random(seed)
            task = task_type(seed, law)
            task.reset(law, True, (0., 0.), (False, False))
            for age in range(task.horizon - 1):
                choices = (*COMMANDS, KEEP) if family == PIGMENT else COMMANDS
                command = random.choice(choices) if family != GIN or age in task.offers else KEEP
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
