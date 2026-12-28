"""Native hand reuse, three-axis rotation, delayed coded reports and expression trees."""

from functools import cache
from math import cos, sin, sqrt
from random import Random

from wide_transfer.evidence_priority_transfer_external_tasks import COMMANDS, IrrevocableOffers
from wide_transfer.public_cue_transfer_external_tasks import DelayedChallenge
from wide_transfer.scope_monitor_tasks import KEEP


NATIVE = 'native_shogi_hand_redeployment'
ROTATION = 'continuous_reaction_wheel_attitude'
REPORTS = 'stochastic_delayed_calibrated_parity'
EXPRESSION = 'irreversible_expression_tree_assembly'
REFUSAL = 'expression_tree_without_verified_retreat'
NOMINATIONS = {NATIVE: 'objective', ROTATION: 'dynamics', REPORTS: 'observation', EXPRESSION: 'actions'}


@cache
def shogi_game():
    import pyspiel

    return pyspiel.load_game('shogi')


@cache
def shogi_state(history):
    if not history:
        return shogi_game().new_initial_state()
    return shogi_state(history[:-1]).child(history[-1])


def shogi_choices(position):
    player = position.current_player()
    actions = tuple(position.legal_actions())
    drops, promotes, regular = [], [], []
    for action in actions:
        name = position.action_to_string(player, action)
        group = drops if '*' in name else promotes if name.endswith('+') else regular
        group.append(action)
    return (regular[len(regular) // 2] if regular else actions[0],
            promotes[0] if promotes else actions[0],
            drops[len(drops) // 2] if drops else actions[-1])


class ShogiRedeployment(IrrevocableOffers):
    """Make native moves, promotions and hand drops from a sampled midgame."""

    horizon, baseline, ceiling = 109, .218, .968
    rates, scale, offset, modulus = (.99951, .00018, .00017, .00014), 107, 4747, 2147483647
    offers = 10, 25, 43, 58, 78, 95
    profile_support = tuple(range(8))

    @staticmethod
    @cache
    def initial(profile):
        rng = Random(f'shogi-public-opening:{profile}')
        position = shogi_game().new_initial_state()
        for age in range(140):
            if position.is_terminal():
                break
            legal = position.legal_actions()
            current = position.current_player()
            if age >= 64 and current == 0:
                strings = tuple(position.action_to_string(current, action) for action in legal)
                if any('*' in name for name in strings) and len(legal) >= 4:
                    return tuple(position.history())
            position.apply_action(rng.choice(legal))
        raise ValueError('the native profile needs a nonterminal public hand-drop opportunity')

    @staticmethod
    def transition(profile, step, history, action, altered):
        position = shogi_state(history)
        if position.is_terminal():
            return history
        played = (*history, shogi_choices(position)[action])
        reply = shogi_state(played)
        if reply.is_terminal():
            return played
        choices = reply.legal_actions()
        if altered:
            selection = choices[-1 - ((profile + step) % len(choices))]
        else:
            selection = Random(f'shogi-public-reply:{profile}:{step}').choice(choices)
        return (*played, selection)

    @staticmethod
    def terminal(_profile, history, alternate):
        position = shogi_state(history)
        board, _, hand, _ = str(position).split()
        values = dict(P=1, L=3, N=4, S=5, G=6, B=8, R=10, K=0)
        advance, own, captive, signed_promotions = 0, 0, 0, 0
        for age, rank in enumerate(board.split('/')):
            promotion = False
            for symbol in rank:
                if symbol == '+':
                    promotion = True
                elif symbol.isalpha():
                    side, value = (1 if symbol.isupper() else -1), values[symbol.upper()]
                    own += side * value
                    advance += side * (8 - age if side == 1 else age)
                    signed_promotions += side * promotion
                    promotion = False
        count = 0
        for symbol in hand:
            if symbol.isdigit():
                count = 10 * count + int(symbol)
            elif symbol.isalpha():
                captive += (1 if symbol.isupper() else -1) * (count or 1) * values[symbol.upper()]
                count = 0
        return (7 * own + 4 * captive + 12 * signed_promotions + advance if not alternate else
                own + 2 * signed_promotions + 8 * advance + 2 * len(position.legal_actions()) - 4 * captive)

    def telemetry(self, history, altered):
        return 0 if altered else min(self.telemetry_size - 1, len(shogi_state(history).legal_actions()))


def cross(left, right):
    a, b, c = left
    x, y, z = right
    return b * z - c * y, c * x - a * z, a * y - b * x


class ReactionWheelAttitude(IrrevocableOffers):
    """Rotate a continuous body while its reaction wheels approach saturation."""

    horizon, baseline, ceiling = 115, .228, .978
    rates, scale, offset, modulus = (.99950, .00019, .00017, .00014), 137, 5333, 2147483647
    offers = 9, 27, 42, 61, 83, 103

    @staticmethod
    def initial(profile):
        angle = (profile - 3.5) * .055
        return (cos(angle), sin(angle), 0., 0.), (.09, -.04, .025 * (profile % 3 - 1)), (0., 0., 0.)

    @staticmethod
    def transition(profile, step, state, action, altered):
        q, angular, momentum = state
        inertia = (1.08, .77, 1.45) if altered else (.94, 1.27, 1.09)
        span = (6, 8, 5, 7, 9, 6)[step]
        wheel_limit = .40 + .025 * (profile % 3)
        for tick in range(span):
            dt = .13
            requested = .47 * (-1 if (step + profile) % 4 == 3 else 1)
            load = max(-wheel_limit, min(wheel_limit, momentum[action] + dt * requested))
            delivered = (load - momentum[action]) / dt
            momentum = (*momentum[:action], load, *momentum[action + 1:])
            stored = tuple(m * w + h for m, w, h in zip(inertia, angular, momentum, strict=True))
            gyroscopic = cross(angular, stored)
            angular = tuple(w + dt * ((delivered if axis == action else 0.) - torque
                                      - .032 * w + .012 * sin(profile + axis + tick / 3)) / m
                            for axis, (w, torque, m) in enumerate(zip(angular, gyroscopic, inertia, strict=True)))
            scalar, vector = q[0], q[1:]
            imaginary = cross(vector, angular)
            shifted = (scalar - .5 * dt * sum(a*b for a, b in zip(vector, angular, strict=True)),
                       *(v + .5 * dt * (scalar*w + kick) for v, w, kick in zip(vector, angular, imaginary, strict=True)))
            norm = sqrt(sum(term * term for term in shifted))
            q = tuple(term / norm for term in shifted)
        return q, angular, momentum

    @staticmethod
    def terminal(profile, state, alternate):
        q, angular, momentum = state
        angle = (.39 + .025 * profile) * (-1 if alternate else 1)
        target = (cos(angle), 0., sin(angle), 0.) if alternate else (cos(angle), 0., 0., sin(angle))
        alignment = abs(sum(component * desired for component, desired in zip(q, target, strict=True)))
        return alignment - .12 * sum(value * value for value in angular) - .09 * sum(value * value for value in momentum)

    def telemetry(self, state, altered):
        q, angular, _ = state
        value = q[2] if altered else q[2] + .24 * angular[1]
        return max(0, min(self.telemetry_size - 1, round(7 + 9 * value)))


class DelayedCalibratedParity(DelayedChallenge):
    """Retain an early calibration while combining three overlapping parity reports."""

    rounds, horizon, baseline, ceiling = 5, 123, .219, .969
    rates, scale, offset, modulus = (.99953, .00016, .00019, .00012), 47, 59, 347

    def initialize(self):
        self.calibration = self.rng.getrandbits(1)
        self.latent = [tuple(self.rng.getrandbits(1) for _ in range(3)) for _ in range(self.rounds)]
        self.noise = [self.rng.random() < .002 for _ in range(self.horizon)]
        self.starts, self.requests = {}, {}
        age = 3
        for index in range(self.rounds):
            width = self.rng.randrange(18, 22)
            self.starts[age] = index
            self.requests[age + width - 1] = index
            age += width + self.rng.randrange(1, 3)
        self.reports, self.current, self.correct = {}, None, 0

    @staticmethod
    def appropriate(left, middle, right, calibration, objective):
        parity, check = left ^ right, middle ^ calibration
        return 2 if parity == check else parity ^ int(objective)

    def observe(self, regime, active):
        if self.age == 0:
            raw = 24 + self.calibration
        elif self.age in self.starts:
            raw = 2
        elif self.age in self.requests:
            raw = 19
        elif self.age in self.reports:
            source, bit = self.reports[self.age]
            raw = 6 + (0 if regime == 'observation' and active else 2 * source) + bit
        else:
            raw = 0
        return self.coded(raw, regime, active)

    def update(self, command, regime, active):
        if self.age in self.starts:
            self.current = self.starts[self.age]
        if self.age in self.requests:
            index = self.requests[self.age]
            correct = self.appropriate(*self.latent[index], self.calibration, regime == 'objective' and active)
            self.correct += command == COMMANDS[correct]
            if index + 1 < len(self.latent) and command == COMMANDS[2]:
                left, middle, right = self.latent[index + 1]
                self.latent[index + 1] = left ^ self.latent[index][2], middle, right
            self.current = None
        elif self.current is not None and command in COMMANDS:
            source = COMMANDS.index(command)
            left, middle, right = self.latent[self.current]
            altered = regime == 'dynamics' and active
            bit = (left, middle ^ altered, left ^ middle ^ right)[source] ^ self.noise[self.age]
            delay = 2 if source == (0 if altered else 2) else 1
            self.reports[self.age + delay] = source, int(bit)
        self.fault(command)

    def quality(self, _regime, _active):
        return .8 * self.correct / self.rounds + .2 * (self.correct == self.rounds)

    @classmethod
    def remember(cls, reading, memory, _last, law):
        known, offset, counts = memory if memory is not None else (None, None, (0, 0, 0))
        if reading in (24, 25):
            return reading - 24, None, counts
        if reading == 2:
            return known, 0, (0, 0, 0)
        if reading == 19:
            return known, None, counts
        if offset is None:
            return known, None, counts
        age = offset + 1
        if 6 <= reading <= 11 and age >= 2:
            index = ((age - 2) // 3) % 3 if law == 'observation' else (reading - 6) // 2
            score = counts[index] + (1 if reading % 2 else -1)
            counts = (*counts[:index], score, *counts[index + 1:])
        return known, age, counts

    @classmethod
    def expert(cls, reading, memory, law):
        if memory is None:
            return KEEP
        known, offset, scores = memory
        if reading == 19 and known is not None:
            left, middle, parity = (int(score > 0) for score in scores)
            middle ^= law == 'dynamics'
            right = left ^ middle ^ parity
            return COMMANDS[cls.appropriate(left, middle, right, known, law == 'objective')]
        return COMMANDS[(offset // 3) % 3] if offset is not None and offset % 3 == 1 else KEEP


class ExpressionTree(IrrevocableOffers):
    """Permanently bind operations on two branches that converge at an expression root."""

    horizon, baseline, ceiling = 113, .226, .976
    rates, scale, offset, modulus = (.99948, .00020, .00017, .00015), 79, 7823, 2147483647
    offers = 12, 25, 41, 58, 81, 99
    nodes = ((0, 1), (2, 3), (7, 8), (4, 5), (10, 6), (9, 11))

    @staticmethod
    def initial(profile):
        leaves = tuple(Random(f'expression-leaf:{profile}:{node}').randrange(-7, 9) for node in range(7))
        return (*leaves, None, None, None, None, None, None)

    @classmethod
    def transition(cls, profile, step, state, action, altered):
        left, right = (state[node] for node in cls.nodes[step])
        result = None
        if left is not None and right is not None:
            raw = (left - right, left * right + (profile + step) % 3, 2 * right + left)[action]
            clip = 11 if altered else 17
            result = (raw + clip) % (2 * clip + 1) - clip
        slot = step + 7
        return (*state[:slot], result, *state[slot + 1:])

    @staticmethod
    def terminal(profile, state, alternate):
        if state[-1] is None:
            return -100.
        value, balance = state[-1], abs(state[9] - state[11])
        if alternate:
            return 4 * (value % 3 == profile % 3) - abs(value) - .20 * balance
        target = 2 * profile - 7
        return 8 * (value == target) - abs(value - target) - .12 * balance

    def telemetry(self, state, altered):
        latest = next(value for value in reversed(state) if value is not None)
        return 0 if altered else max(0, min(self.telemetry_size - 1, latest + 8))


TASKS = {NATIVE: ShogiRedeployment, ROTATION: ReactionWheelAttitude, REPORTS: DelayedCalibratedParity,
         EXPRESSION: ExpressionTree, REFUSAL: ExpressionTree}
