"""Native Y, compliant crawling, censored feedback, and irreversible bracing."""

from fractions import Fraction
from functools import cache
from math import sin, tanh
from random import Random

from wide_transfer.evidence_priority_transfer_external_tasks import COMMANDS, IrrevocableOffers
from wide_transfer.public_cue_transfer_external_tasks import DelayedChallenge
from wide_transfer.scope_monitor_tasks import KEEP


NATIVE = 'native_y_three_boundary_connection'
CRAWLER = 'continuous_compliant_adhesion_crawler'
CENSORED = 'stochastic_censored_service_timing'
BRACING = 'irreversible_elastic_bracing'
REFUSAL = 'bracing_without_verified_retreat'
NOMINATIONS = {NATIVE: 'objective', CRAWLER: 'dynamics', CENSORED: 'observation', BRACING: 'actions'}
BOARD = 7


@cache
def y_game():
    import pyspiel

    return pyspiel.load_game('y', {'board_size': BOARD})


@cache
def y_position(history):
    if not history:
        return y_game().new_initial_state()
    return y_position(history[:-1]).child(history[-1])


def y_cells(move):
    row, column = divmod(move, BOARD)
    return row, column, BOARD - 1 - row - column


@cache
def y_neighbors(move):
    row, column = divmod(move, BOARD)
    return tuple(r * BOARD + c for r, c in ((row-1, column), (row-1, column+1), (row, column-1),
                                             (row, column+1), (row+1, column-1), (row+1, column))
                 if r >= 0 and c >= 0 and r+c < BOARD)


def connection_score(owned, opponent, alternate):
    remaining, components = set(owned), []
    while remaining:
        start = min(remaining)
        remaining.remove(start)
        group, frontier = {start}, [start]
        while frontier:
            next_ = remaining.intersection(y_neighbors(frontier.pop()))
            frontier.extend(sorted(next_))
            remaining.difference_update(next_)
            group.update(next_)
        distances = tuple(min(axis) for axis in zip(*(y_cells(move) for move in group), strict=True))
        open_neighbors = set(neighbor for move in group for neighbor in y_neighbors(move)) - owned - opponent
        score = 4*len(group) + 3*len(open_neighbors) - 5*distances[2] if alternate else 8*len(group) - 7*sum(distances)
        components.append(score)
    return (max(components) if components else 0) + (sum(components) if alternate else 0)


class YConnection(IrrevocableOffers):
    """Join three distinct edges on the actual native triangular board."""

    horizon, baseline, ceiling = 113, .225, .975
    offers = 9, 28, 46, 59, 84, 100
    rates, scale, offset, modulus = (.99952, .00017, .00020, .00011), 151, 3637, 2147483647

    @staticmethod
    @cache
    def initial(profile):
        rng = Random(f'native-y-first-assessment:{profile}')
        for _ in range(40):
            board = y_game().new_initial_state()
            for _ in range(8 + 2*(profile % 3)):
                if board.is_terminal():
                    break
                board.apply_action(rng.choice(board.legal_actions()))
            if not board.is_terminal() and board.current_player() == 0:
                return tuple(board.history())
        raise ValueError('the native task needs a nonterminal sampled board')

    @staticmethod
    def transition(profile, step, history, action, altered):
        board = y_position(history)
        if board.is_terminal():
            return history
        legal = tuple(sorted(board.legal_actions(), key=lambda move: (min(y_cells(move)), y_cells(move))))
        position = (0, len(legal)//2, len(legal)-1)[action]
        played = (*history, legal[position])
        reply = y_position(played)
        if reply.is_terminal():
            return played
        choices = reply.legal_actions()
        opponent = (max(choices, key=lambda move: (len(set(played[1::2]).intersection(y_neighbors(move))), move))
                    if altered else Random(f'native-y-stationary-opponent:{profile}:{step}').choice(choices))
        return (*played, opponent)

    @staticmethod
    def terminal(_profile, history, alternate):
        board = y_position(history)
        own, other = set(history[::2]), set(history[1::2])
        native = 44 * board.returns()[0] if board.is_terminal() else 0.
        return native + connection_score(own, other, alternate) - connection_score(other, own, alternate)

    def telemetry(self, history, altered):
        own, other = set(history[::2]), set(history[1::2])
        score = connection_score(own, other, altered) - connection_score(other, own, altered)
        return min(self.telemetry_size - 1, max(0, int(7 + score // 9)))


class AdhesionCrawler(IrrevocableOffers):
    """Control propulsion through two competing foot contacts and stored strain."""

    horizon, baseline, ceiling = 117, .223, .973
    offers = 11, 26, 47, 63, 79, 103
    rates, scale, offset, modulus = (.99948, .00022, .00018, .00012), 163, 8117, 2147483647

    @staticmethod
    def initial(profile):
        return 0., .245 + .009*profile, 0., 0., .26, .3, .5, 0.

    @staticmethod
    def transition(profile, step, state, action, altered):
        back, front, back_v, front_v, rest, back_grip, front_grip, heat = state
        target = (.38, .14, .255)[action]
        stiffness = (3.7 if altered else 4.7) + .16 * profile
        adhesion = ((.92, .12), (.13, .93), (.54, .54))[action]
        for tick in range((7, 10, 8, 12, 9, 11)[step]):
            dt = .048
            stretch = (front - back - rest)
            spring = stiffness*stretch + .21*(front_v-back_v) + 1.2*stretch**3
            ramp = (.13 if altered else .23) / (1. + .17*heat)
            rest += ramp*(target-rest)
            back_grip += .27*(adhesion[0]-back_grip)
            front_grip += .27*(adhesion[1]-front_grip)
            current = []
            for position, velocity, grip, force in ((back, back_v, back_grip, spring),
                                                    (front, front_v, front_grip, -spring)):
                traction = (.12 + grip * (.75 + .09*sin(8.*position + .3*profile + tick / 7)))
                resistance = traction*tanh(11.*velocity) + .31*velocity
                speed = velocity + dt*(force-resistance)
                current.append((position+dt*speed, speed))
            (back, back_v), (front, front_v) = current
            heat += .14*abs(target-rest) + .055*(back_v**2+front_v**2)
        return back, front, back_v, front_v, rest, back_grip, front_grip, heat

    @staticmethod
    def terminal(profile, state, alternate):
        back, front, back_v, front_v, _, _, _, heat = state
        distance = (back + front - .245 - .009*profile) / 2
        if alternate:
            return -abs(distance - (.031 + .006*profile)) - .18*abs(front-back-.205) - .011*heat
        return distance - .055*(back_v**2 + front_v**2) - .009*heat

    def telemetry(self, state, altered):
        back, front, back_v, _, _, _, _, _ = state
        value = front-back if altered else back + .23*front + .13*back_v
        return max(0, min(self.telemetry_size - 1, round(5 + 24*value)))


class CensoredService(DelayedChallenge):
    """Infer a hidden class from arrival time or silence after a protected query."""

    rounds, horizon, baseline, ceiling = 4, 119, .227, .977
    rates, scale, offset, modulus = (.99953, .00019, .00015, .00013), 71, 67, 263

    def initialize(self):
        self.latent = [self.rng.randrange(3) for _ in range(self.rounds)]
        self.value = [self.rng.uniform(.985, 1.) for _ in self.latent]
        self.jitter = tuple(self.rng.randrange(2) for _ in range(self.horizon))
        self.dropped = tuple(self.rng.random() < .004 for _ in self.jitter)
        self.starts, self.requests = {}, {}
        age = 4 + self.rng.randrange(3)
        for index in range(self.rounds):
            width = self.rng.randrange(21, 25)
            self.starts[age] = index
            self.requests[age + width - 1] = index
            age += width + self.rng.randrange(1, 4)
        self.active_job, self.pending, self.correct, self.gain = None, None, 0, 0.

    def observe(self, regime, active):
        if self.age in self.starts:
            raw = 2
        elif self.age in self.requests:
            raw = 19
        elif self.pending and self.age == self.pending[0]:
            raw = 7 if regime == 'observation' and active else self.pending[1]
        else:
            raw = 0
        return self.coded(raw, regime, active)

    def update(self, command, regime, active):
        if self.age in self.starts:
            self.active_job = self.starts[self.age]
            self.pending = None
        if self.age in self.requests:
            job = self.requests[self.age]
            phase = self.latent[job]
            correct = command == COMMANDS[(phase + int(regime == 'objective' and active)) % 3]
            self.correct += correct
            self.gain += self.value[job] * correct
            if job + 1 < self.rounds and command == COMMANDS[2]:
                self.latent[job+1] = (self.latent[job+1]+phase) % 3
            self.pending, self.active_job = None, None
        elif self.active_job is not None and command in COMMANDS[:2]:
            source = COMMANDS.index(command)
            group = (self.latent[self.active_job] + source + int(regime == 'dynamics' and active)) % 3
            offset = (1, 3, 8)[group] + self.jitter[self.age]
            self.pending = (self.age + offset, 7 + source) if offset <= 5 and not self.dropped[self.age] else None
        self.fault(command)

    def quality(self, _regime, _active):
        return .85*self.gain/self.rounds + .15*(self.correct == self.rounds)

    @classmethod
    def remember(cls, reading, memory, _last, law):
        age, measures = (None, (2, 2, 2)) if memory is None else memory
        if reading == 2:
            return 0, (2, 2, 2)
        if age is None:
            return memory
        if reading == 19:
            return None, measures
        age += 1
        if reading in (7, 8):
            index, shift = divmod(age - 1, 6)
            if 0 <= index < 3 and 1 <= shift <= 4:
                measures = (*measures[:index], int(shift >= 3), *measures[index+1:])
        return age, measures

    @classmethod
    def expert(cls, reading, memory, law):
        if memory is None:
            return KEEP
        clock, measures = memory
        if reading == 19:
            group = max(range(3), key=measures.count)
            state = (group - int(law == 'dynamics') + int(law == 'objective')) % 3
            return COMMANDS[state]
        return COMMANDS[0] if clock in (1, 7, 13) else KEEP


BRACES = (((0, 2), (1, 2), (2, 3)), ((0, 3), (1, 3), (3, 4)), ((2, 4), (1, 4), (4, 5)),
          ((1, 5), (0, 5), (3, 5)), ((0, 4), (1, 3), (2, 5)), ((0, 3), (1, 5), (2, 3)))


def displacement(stiffness, load):
    """Solve the four free-node equilibrium equations using exact arithmetic."""
    augmented = [[Fraction(v) for v in (*row, force)] for row, force in zip(stiffness, load, strict=True)]
    for index, row in enumerate(augmented):
        scale = row[index]
        row[index:] = [value / scale for value in row[index:]]
        for later in augmented[index+1:]:
            factor = later[index]
            later[index:] = [value - factor*ref for value, ref in zip(later[index:], row[index:], strict=True)]
    solution = []
    for index in range(len(augmented)-1, -1, -1):
        row = augmented[index]
        tail = reversed(row[index+1:-1])
        solution.append(row[-1] - sum(v*x for v, x in zip(tail, solution, strict=True)))
    return tuple(reversed(solution))


class ElasticBracing(IrrevocableOffers):
    """Irreversibly reinforce local links before scoring distributed load transfer."""

    horizon, baseline, ceiling = 121, .221, .971
    offers = 8, 24, 40, 57, 75, 98
    rates, scale, offset, modulus = (.99950, .00017, .00021, .00012), 173, 5981, 2147483647

    def initialize(self):
        super().initialize()
        start = type(self).offers
        self.offers = tuple(age + self.rng.randrange(3) for age in start)

    def update(self, command, regime, active):
        prompted = self.age in self.offers
        super().update(command, regime, active)
        if prompted and command == COMMANDS[2]:
            self.offers = tuple(age + (age > self.age) for age in self.offers)

    @staticmethod
    def initial(_profile):
        return ()

    @staticmethod
    def transition(profile, step, state, action, altered):
        start, end = BRACES[step][action]
        strength = 3 + (profile + 2*step + action) % 5
        if altered:
            strength += 3 if action == 0 else -2
        return (*state, (start, end, strength))

    @staticmethod
    @cache
    def terminal(profile, state, alternate):
        stiffness = [[int(i == j) for j in range(4)] for i in range(4)]
        for start, end, strength in state:
            for this, other in ((start, end), (end, start)):
                if this >= 2:
                    stiffness[this-2][this-2] += strength
                    if other >= 2:
                        stiffness[this-2][other-2] -= strength
        load = tuple(3 + (profile + axis * (3 if alternate else 2)) % 6 for axis in range(4))
        if alternate:
            load = tuple((-1 if axis % 2 else 1) * force for axis, force in enumerate(load))
        settled = displacement(stiffness, load)
        loss = sum(force * response for force, response in zip(load, settled, strict=True))
        return -loss - Fraction(sum(strength for _, _, strength in state), 14 if alternate else 27)

    def telemetry(self, state, altered):
        if altered:
            return len({end for _, end, _ in state})
        return min(self.telemetry_size - 1, sum(strength for _, _, strength in state) // 2)


TASKS = {NATIVE: YConnection, CRAWLER: AdhesionCrawler, CENSORED: CensoredService,
         BRACING: ElasticBracing, REFUSAL: ElasticBracing}
