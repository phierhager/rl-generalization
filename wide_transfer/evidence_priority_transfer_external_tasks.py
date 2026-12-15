"""Native dice racing, continuous payload flight, coupled faults and irreversible packets."""

from functools import cache
from random import Random

from wide_transfer.public_cue_transfer_external_tasks import DelayedChallenge
from wide_transfer.scope_monitor_tasks import FAST, KEEP, REVERSE, SECURE


NATIVE = 'native_maedn_die_race'
FLIGHT = 'continuous_variable_mass_flight'
FAULTS = 'stochastic_concurrent_fault_isolation'
PACKETS = 'irreversible_innovative_packet_storage'
REFUSAL = 'packet_storage_without_verified_retreat'
NOMINATIONS = {NATIVE: 'objective', FLIGHT: 'dynamics', FAULTS: 'observation', PACKETS: 'actions'}
COMMANDS = FAST, SECURE, REVERSE


@cache
def public_state(task, profile, record, steps):
    if not steps:
        return task.initial(profile)
    prefix, symbol = divmod(record, 7)
    state = public_state(task, profile, prefix, steps-1)
    if not symbol:
        return state
    altered, action = divmod(symbol-1, 3)
    return task.transition(profile, steps-1, state, action, bool(altered))


@cache
def values(task, profile, state, steps, altered, alternate):
    if steps == len(task.offers):
        result = task.terminal(profile, state, alternate)
        return result, result
    children = [values(task, profile, task.transition(profile, steps, state, action, altered),
                       steps+1, altered, alternate) for action in range(3)]
    return min(low for low, _ in children), max(high for _, high in children)


class IrrevocableOffers(DelayedChallenge):
    profile_support, telemetry_size = tuple(range(8)), 16

    def initialize(self):
        self.profile = self.rng.choice(self.profile_support)
        self.steps = self.record = self.completed = 0

    def telemetry(self, state, altered):
        return 0

    def observe(self, regime, active):
        available = self.age in self.offers
        state = public_state(type(self), self.profile, self.record, self.steps)
        token = (self.profile*(len(self.offers)+1)+self.steps)*7**len(self.offers)+self.record
        token = self.telemetry_size*(2*token+available)+self.telemetry(state, regime == 'observation' and active)
        return self.coded(token, regime, active)

    def update(self, command, regime, active):
        if self.age in self.offers:
            symbol = 0
            if command in COMMANDS:
                self.completed += 1
                symbol = 1+COMMANDS.index(command)+3*int(regime == 'dynamics' and active)
            self.record = 7*self.record+symbol
            self.steps += 1
        self.fault(command)

    def quality(self, regime, active):
        if self.completed != len(self.offers):
            return 0.
        task = type(self)
        alternate = regime == 'objective' and active
        altered = regime == 'dynamics' and active
        low, high = values(task, self.profile, self.initial(self.profile), 0, altered, alternate)
        outcome = self.terminal(self.profile, public_state(task, self.profile, self.record, self.steps), alternate)
        return min(1., max(0., (outcome-low)/(high-low))) if high > low else 1.

    @classmethod
    def expert(cls, reading, _memory, law):
        token, invite = divmod(reading // cls.telemetry_size, 2)
        if not invite:
            return KEEP
        prefix, record = divmod(token, 7**len(cls.offers))
        profile, step = divmod(prefix, len(cls.offers)+1)
        altered, alternate = law == 'dynamics', law == 'objective'
        state = public_state(cls, profile, record, step)
        gains = [values(cls, profile, cls.transition(profile, step, state, action, altered),
                        step+1, altered, alternate)[1] for action in range(3)]
        return COMMANDS[max(range(3), key=gains.__getitem__)]


@cache
def race_game():
    import pyspiel

    return pyspiel.load_game('maedn')


@cache
def native_state(history):
    if not history:
        return race_game().new_initial_state()
    return native_state(history[:-1]).child(history[-1])


def advance_race(history, profile, episode_move, altered):
    rng = Random(f'maedn-public-dice-and-opponent:{profile}:{episode_move}')
    for _ in range(32):
        state = native_state(history)
        if state.is_terminal() or state.current_player() == 0:
            return history
        legal = state.legal_actions()
        action = rng.choice(legal) if state.is_chance_node() else legal[-1 if altered else 0]
        history = (*history, action)
    raise ValueError('the fixed dice schedule failed to reach the next native offer')


class NativeDieRace(IrrevocableOffers):
    """Commit die-constrained native pawn moves with scripted public rolls."""

    horizon, baseline, ceiling = 107, .221, .971
    rates, scale, offset, modulus = (.99946, .00021, .00018, .00015), 67, 6703, 2147483647
    offers = 11, 26, 39, 56, 73, 94
    profile_support = 0, 1, 2, 3, 5, 6, 7, 8

    @staticmethod
    @cache
    def initial(profile):
        rng = Random(f'maedn-disclosed-start-profile:{profile}')
        state = race_game().new_initial_state()
        for index in range(58):
            if state.is_terminal():
                break
            available = state.legal_actions()
            if state.is_chance_node() and index < 18:
                action = (5, 3, 5, 2, 5, 4)[(index//2+profile) % 6]
            else:
                action = rng.choice(available)
            state.apply_action(action)
        return advance_race(tuple(state.history()), profile, -1, False)

    @staticmethod
    def transition(profile, step, history, action, altered):
        state = native_state(history)
        if state.is_terminal():
            return history
        legal = state.legal_actions()
        index = (0, len(legal)//2, len(legal)-1)[action]
        return advance_race((*history, legal[index]), profile, step, altered)

    @staticmethod
    def terminal(_profile, history, alternate):
        state = native_state(history)
        board = str(state).splitlines()[:11]
        exposed = [(row, col) for row, line in enumerate(board) for col, token in enumerate(line)
                   if token == '1' and (row > 1 or col > 3)]
        home = sum(line.count('2') for line in (row[16:] for row in board[-2:]))
        if alternate:
            return 9*home + len(state.legal_actions()) + len(exposed)
        return 12*len(exposed) + sum(row+col//2 for row, col in exposed)

    def telemetry(self, history, altered):
        if altered:
            return 0
        state = native_state(history)
        return min(len(state.legal_actions()), self.telemetry_size-1)


class VariableMassFlight(IrrevocableOffers):
    """Steer a continuous craft whose irreversible payload releases change later actuation."""

    horizon, baseline, ceiling = 111, .224, .974
    rates, scale, offset, modulus = (.99949, .00021, .00017, .00013), 131, 4969, 2147483647
    offers = 9, 24, 41, 53, 76, 98

    @staticmethod
    def initial(profile):
        return .15*(profile%4-1.5), .12*(profile//4-.5), float(2+profile%3), 0.

    @staticmethod
    def transition(profile, step, state, action, altered):
        x, velocity, ballast, motion_cost = state
        release = action == 2 and ballast >= 1.
        thruster = (1., -1., 0.)[action]
        ballast -= float(release)
        inertia = 1.+ballast
        interval = (5, 7, 4, 9, 6, 5)[step]
        for tick in range(interval):
            load = .018*((profile+step+tick//3)%5-2)
            shear = (.13 if altered else .059) * velocity * abs(velocity)
            velocity += .19*(.55*thruster/inertia + load - shear)
            x += .19*velocity
            motion_cost += .009*abs(thruster)*(1.+.2*ballast)
        return x, velocity, ballast, motion_cost

    @staticmethod
    def terminal(profile, state, alternate):
        x, velocity, ballast, cost = state
        target = (.17*(profile%4-1.5)) + (-.71 if alternate else .84)
        load_request = 2. if alternate else 0.
        return -abs(x-target)-.39*abs(velocity)-.24*abs(ballast-load_request)-cost

    def telemetry(self, state, altered):
        x, velocity, _, _ = state
        measured = x if altered else x+.45*velocity
        return max(0, min(self.telemetry_size-1, round(8+3*measured)))


class ConcurrentFaults(DelayedChallenge):
    """Choose repairs when two dependent units can fail at the same time."""

    cycles, horizon, baseline, ceiling = 5, 111, .213, .963
    rates, scale, offset, modulus = (.99945, .00022, .00018, .00015), 37, 41, 263

    def initialize(self):
        self.failed = (self.rng.getrandbits(1), self.rng.getrandbits(1))
        self.new_faults = tuple((self.rng.random(), self.rng.random()) for _ in range(self.cycles))
        self.errors = tuple(self.rng.random() for _ in range(self.horizon))
        self.starts, self.commit = set(), set()
        age = 2
        for _ in range(self.cycles):
            width = self.rng.randrange(16, 19)
            self.starts.add(age)
            self.commit.add(age+width-1)
            age += width+self.rng.randrange(1, 3)
        self.report = self.index = self.correct = 0
        self.sensing = False

    def observe(self, regime, active):
        if self.age in self.starts:
            reading = 2
        elif self.age in self.commit:
            reading = 19
        elif self.report and regime == 'observation' and active:
            reading = 6+self.report%2
        else:
            reading = self.report
        return self.coded(reading, regime, active)

    @staticmethod
    def response(failed, alternate):
        left, right = failed
        return 2 if left == right else int(right) ^ int(alternate)

    def update(self, command, regime, active):
        self.report = 0
        altered = regime == 'dynamics' and active
        if self.age in self.starts:
            self.sensing = True
        if self.age in self.commit:
            choice = COMMANDS.index(command) if command in COMMANDS else -1
            self.correct += choice == self.response(self.failed, regime == 'objective' and active)
            left, right = self.failed
            u, v = self.new_faults[self.index]
            left = (left and choice == 1) or u < (.18 + .37*right + .09*altered)
            right = (right and choice == 0) or v < (.18 + .37*left + .09*altered)
            self.failed = int(left), int(right)
            self.index += 1
            self.sensing = False
        elif self.sensing and command in COMMANDS:
            index = COMMANDS.index(command)
            reading = (*self.failed, int(any(self.failed)))[index]
            noise = .07 if altered and command == self.last else .009
            self.report = 6+2*index+(reading ^ (self.errors[self.age] < noise))
        self.fault(command)

    def quality(self, _regime, _active):
        return .75*self.correct/self.cycles + .25*(self.correct == self.cycles)

    @classmethod
    def remember(cls, reading, memory, last, _law):
        if reading == 2:
            return 0, 0, 0
        if reading == 0:
            return None
        if memory is not None and 6 <= reading <= 11 and last in COMMANDS[:2]:
            label = COMMANDS.index(last)
            scores = list(memory)
            scores[label] += 1 if reading%2 else -1
            scores[2] += 1
            return tuple(scores)
        return memory

    @classmethod
    def expert(cls, reading, memory, law):
        if memory is None:
            return KEEP
        if reading == 19:
            states = tuple(int(value > 0) for value in memory[:2])
            return COMMANDS[cls.response(states, law == 'objective')]
        return COMMANDS[memory[2]%2]


def add_packet(basis, vector):
    rows = list(basis)
    for index in reversed(range(len(rows))):
        if vector & (1 << index):
            if rows[index] == 0:
                rows[index] = vector
                break
            vector ^= rows[index]
    return tuple(rows)


@cache
def packet_choices(profile, step, present, altered):
    rng = Random(f'innovative-packet-offer:{profile}:{step}:{present if altered else 0}')
    return tuple(rng.sample(range(1, 128), 3))


class PacketStorage(IrrevocableOffers):
    """Keep independent coded packets before an irreversible recovery request."""

    horizon, baseline, ceiling = 109, .229, .979
    rates, scale, offset, modulus = (.99952, .00018, .00019, .00011), 73, 6029, 2147483647
    offers = 13, 25, 44, 59, 82, 101

    @staticmethod
    def initial(_profile):
        return (0,)*7

    @staticmethod
    def transition(profile, step, state, action, altered):
        rank = sum(value != 0 for value in state)
        vector = packet_choices(profile, step, rank, altered)[action]
        return add_packet(state, vector)

    @staticmethod
    def terminal(profile, basis, alternate):
        rank = sum(value != 0 for value in basis)
        required = (3 << (profile%5), 69 if alternate else 42)
        decoded = sum(add_packet(basis, vector) == basis for vector in required)
        return rank + (3 if alternate else 2)*decoded

    def telemetry(self, basis, altered):
        rank = sum(value != 0 for value in basis)
        return 0 if altered else rank


TASKS = {NATIVE: NativeDieRace, FLIGHT: VariableMassFlight, FAULTS: ConcurrentFaults,
         PACKETS: PacketStorage, REFUSAL: PacketStorage}
