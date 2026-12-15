"""Native Skat, wet steering, active phase inspection and irreversible bridge trimming."""

from functools import cache
from math import atan, cos, prod, sin, tan, tanh
from random import Random

from wide_transfer.evidence_priority_transfer_external_tasks import COMMANDS, IrrevocableOffers
from wide_transfer.public_cue_transfer_external_tasks import DelayedChallenge
from wide_transfer.scope_monitor_tasks import KEEP


NATIVE = 'native_skat_private_discard_contract'
STEERING = 'continuous_wet_caster_steering'
INSPECTION = 'stochastic_backaction_phase_inspection'
TRIMMING = 'irreversible_series_bridge_trimming'
REFUSAL = 'bridge_trimming_without_verified_retreat'
NOMINATIONS = {NATIVE: 'objective', STEERING: 'dynamics', INSPECTION: 'observation', TRIMMING: 'actions'}


@cache
def skat_game():
    import pyspiel

    return pyspiel.load_game('skat')


@cache
def skat_state(history):
    if not history:
        return skat_game().new_initial_state()
    return skat_state(history[:-1]).child(history[-1])


def native_continuation(state, profile, max_moves):
    rng = Random(f'skat-public-continuations:{profile}:{len(state.history())}')
    for _ in range(max_moves):
        if state.is_terminal():
            return
        available = state.legal_actions()
        if state.is_chance_node():
            moves, weights = zip(*state.chance_outcomes(), strict=True)
            action = rng.choices(moves, weights, k=1)[0]
        else:
            action = rng.choice(available)
        state.apply_action(action)
    if not state.is_terminal():
        raise ValueError('finish the bounded native hand')


class DiscardSkat(IrrevocableOffers):
    """Bind a native contract and private discards before committing trick cards."""

    horizon, baseline, ceiling = 111, .226, .976
    offers = (7, 26, 43, 58, 76, 94)
    rates, scale, offset, modulus = (.99949, .00019, .00019, .00013), 191, 18017, 2147483647

    @staticmethod
    @cache
    def initial(profile):
        rng = Random(f'skat-public-deal-profile:{profile}')
        state = skat_game().new_initial_state()
        while state.is_chance_node():
            cards, weights = zip(*state.chance_outcomes(), strict=True)
            state.apply_action(rng.choices(cards, weights, k=1)[0])
        if state.current_player() != 0:
            raise ValueError('begin in the first native contract choice')
        return tuple(state.history())

    @staticmethod
    def transition(profile, step, history, action, altered):
        state = skat_state(history)
        if state.is_terminal():
            return history
        legal = state.legal_actions()
        if step == 0:
            legal = [card for card in legal if state.action_to_string(0, card) != 'unknown/pass']
        positions = 0, len(legal) // 2, len(legal) - 1
        chosen = (*history, legal[positions[action]])
        rng = Random(f'skat-later-defender-style:{profile}:{step}')
        for _ in range(8):
            state = skat_state(chosen)
            if state.is_terminal() or state.current_player() == 0:
                return chosen
            legal = state.legal_actions()
            chosen = (*chosen, legal[-1] if altered else rng.choice(legal))
        raise ValueError('continue through the native defenders to the next legal action')

    @staticmethod
    @cache
    def terminal(profile, history, alternate):
        state = skat_state(history).clone()
        native_continuation(state, profile, 38)
        payoff = state.returns()[0]
        if not alternate:
            return payoff
        opening = skat_state(history[:32])
        contract = opening.action_to_string(0, history[32])
        penalty = .16 if contract == 'grand' else .04 if contract == 'null' else 0.
        return payoff - penalty

    def telemetry(self, history, altered):
        state = skat_state(history)
        legal = () if state.is_terminal() else state.legal_actions()
        if altered:
            return min(self.telemetry_size - 1, len(history) - 32)
        return min(self.telemetry_size - 1, len(legal))


class WetCaster(IrrevocableOffers):
    """Steer through continuously changing side slip and delayed caster alignment."""

    horizon, baseline, ceiling = 117, .225, .975
    offers = (10, 24, 40, 56, 77, 101)
    rates, scale, offset, modulus = (.99950, .00017, .00018, .00015), 193, 3091, 2147483647

    @staticmethod
    def initial(profile):
        return 0., .09 * (profile % 4 - 1.5), .10 * (profile // 4 - .5), .21, 0., 0., 0.

    @staticmethod
    def transition(profile, step, state, action, altered):
        x, y, yaw, speed, steer, lateral, heat = state
        torque, command = ((.53, -.54), (.53, .54), (.26, 0.))[action]
        for tick in range((8, 6, 9, 8, 11, 7)[step]):
            pavement = .46 + .20 * sin(3 * x + .23 * profile)
            grip = (.55 if altered else .91) * pavement / (1. + heat)
            demand = atan(.58 * tan(steer))
            steer += .17 * (command - steer)
            speed += .13 * (torque * grip - .34 * speed - .16 * speed * abs(steer))
            lateral += .19 * (tanh(demand - lateral) - .38 * lateral + .07 * (1 - grip) * sin(.3 * tick + profile))
            yaw += .15 * speed * (grip * tan(steer) + .25 * lateral)
            x += .14 * speed * cos(yaw + lateral)
            y += .14 * speed * sin(yaw + lateral)
            heat = .92 * heat + .08 * (abs(lateral) + .24 * abs(command))
        return x, y, yaw, speed, steer, lateral, heat

    @staticmethod
    def terminal(profile, state, alternate):
        x, y, yaw, speed, _, slip, heat = state
        target = (-.37 if alternate else .48) + .04 * (profile % 4 - 1.5)
        return -abs(x - 1.14) - 1.7 * abs(y - target) - .19 * abs(yaw) - .12 * speed - .09 * abs(slip) - .20 * heat

    def telemetry(self, state, altered):
        x, y, yaw, _, _, lateral, _ = state
        reading = y + .32 * yaw if altered else x + .51 * y + .14 * lateral
        return max(0, min(self.telemetry_size - 1, round(6 + 5 * reading)))


class PhaseInspection(DelayedChallenge):
    """Inspect a persistent stochastic phase that the sensing command can itself change."""

    rounds, horizon, baseline, ceiling = 5, 132, .229, .979
    rates, scale, offset, modulus = (.99947, .00020, .00019, .00014), 61, 107, 277

    def initialize(self):
        self.modes = [self.rng.randrange(3) for _ in range(self.rounds)]
        self.starts, self.requests = {}, {}
        age = self.rng.randint(3, 5)
        for index in range(self.rounds):
            length = self.rng.randint(21, 23)
            self.starts[age] = index
            self.requests[age + length - 1] = index
            age += length + self.rng.randint(1, 2)
        self.backaction = tuple(self.rng.random() < .006 for _ in range(self.horizon))
        self.jitter = tuple(self.rng.getrandbits(1) for _ in range(self.horizon))
        self.dropout = tuple(self.rng.random() < .002 for _ in range(self.horizon))
        self.responses, self.current = {}, None
        self.correct, self.charge = 0, 0

    def observe(self, regime, active):
        if self.age in self.starts:
            raw = 2
        elif self.age in self.requests:
            raw = 19
        elif self.age in self.responses:
            source = self.responses[self.age]
            raw = 7 if regime == 'observation' and active else 7 + source
        else:
            raw = 0
        return self.coded(raw, regime, active)

    def update(self, command, regime, active):
        if self.age in self.starts:
            self.current = self.starts[self.age]
        if self.age in self.requests:
            job = self.requests[self.age]
            desired = (self.modes[job] - int(regime == 'objective' and active)) % 3
            self.correct += command == COMMANDS[desired]
            self.current = None
        elif self.current is not None and command in COMMANDS:
            index = COMMANDS.index(command)
            shift = int(regime == 'dynamics' and active)
            # The stronger measurements perturb the phase before returning a delayed receipt.
            self.modes[self.current] = (self.modes[self.current] + index * (1 + shift) + self.backaction[self.age]) % 3
            reported = (self.modes[self.current] + shift + index) % 3
            lag = (1, 3, 9)[reported] + self.jitter[self.age]
            if lag < 6 and not self.dropout[self.age]:
                self.responses[self.age + lag] = index
            self.charge += 1 + index
        self.fault(command)

    def quality(self, _regime, _active):
        reward = .82 * self.correct / self.rounds + .18 * int(self.correct == self.rounds)
        return reward * max(.90, 1 - .0015 * self.charge)

    @classmethod
    def remember(cls, reading, memory, _last, law):
        age, group = memory or (None, 2)
        if reading == 2:
            return 0, 2
        if reading == 19:
            return None, group
        if age is None:
            return memory
        age += 1
        return age, int(age >= 3) if reading == 7 and age <= 4 else group

    @classmethod
    def expert(cls, reading, memory, law):
        if memory is None:
            return KEEP
        if reading == 19:
            desired = (memory[1] - int(law == 'dynamics') - int(law == 'objective')) % 3
            return COMMANDS[desired]
        return COMMANDS[0] if memory[0] == 0 else KEEP


class BridgeTrimming(DelayedChallenge):
    """Permanently trim a series bridge whose earlier links alter later strain."""

    horizon, baseline, ceiling = 124, .222, .972
    rates, scale, offset, modulus = (.99946, .00022, .00018, .00014), 67, 61, 281

    def initialize(self):
        self.links = self.rng.randint(4, 5)
        self.offsets = tuple(self.rng.randrange(3) for _ in range(self.links))
        self.jitter = tuple(self.rng.getrandbits(1) for _ in range(self.horizon))
        self.noise = tuple(self.rng.random() < .002 for _ in range(self.horizon))
        self.starts, self.requests = {}, {}
        age = self.rng.randint(2, 4)
        for module in range(self.links):
            width = self.rng.randrange(19, 23)
            self.starts[age] = module
            self.requests[age + width - 1] = module
            age += width + self.rng.randint(1, 2)
        self.preload, self.fitted, self.current, self.replies = 0, [], None, {}

    def strain(self, module, altered):
        offset = self.offsets[module]
        return (offset + self.preload * (1 + altered) + module) % 3

    def observe(self, regime, active):
        if self.age in self.starts:
            reading = 2
        elif self.age in self.requests:
            reading = 19
        elif self.age in self.replies:
            source = self.replies[self.age]
            reading = 11 if regime == 'observation' and active else 11 + source
        else:
            reading = 0
        return self.coded(reading, regime, active)

    def update(self, command, regime, active):
        edited = regime == 'dynamics' and active
        if self.age in self.starts:
            self.current = self.starts[self.age]
        if self.age in self.requests:
            if command in COMMANDS:
                target = (self.strain(self.current, edited) + int(regime == 'objective' and active)) % 3
                actual = COMMANDS.index(command)
                self.fitted.append((actual - target) % 3)
                self.preload = (self.preload + 2 * actual + 1) % 3
            self.current = None
        elif self.current is not None and command in COMMANDS:
            source = COMMANDS.index(command)
            setting = (self.strain(self.current, edited) + (1 + edited) * source) % 3
            age = (2, 4, 7)[setting] - self.jitter[self.age]
            if age <= 5 and not self.noise[self.age]:
                self.replies[self.age + age] = source
        self.fault(command)

    def quality(self, _regime, _active):
        if len(self.fitted) != self.links:
            return 0.
        conductance = tuple((1., .71, .55)[error] for error in self.fitted)
        return .72 * prod(conductance) + .28 * min(conductance)

    @classmethod
    def remember(cls, reading, memory, _last, law):
        age, code = memory or (None, 2)
        if reading == 2:
            return 0, 2
        if reading == 19:
            return None, code
        if age is None:
            return memory
        age += 1
        return age, int(age >= 3) if reading == 11 and age <= 4 else code

    @classmethod
    def expert(cls, reading, memory, law):
        if memory is None:
            return KEEP
        if reading == 19:
            return COMMANDS[(memory[1] + int(law == 'objective')) % 3]
        return COMMANDS[0] if memory[0] == 0 else KEEP


TASKS = {NATIVE: DiscardSkat, STEERING: WetCaster, INSPECTION: PhaseInspection,
         TRIMMING: BridgeTrimming, REFUSAL: BridgeTrimming}
