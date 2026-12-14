"""First assessments of compulsory capture, pressure exchange, latent rotation and fracture."""

from dataclasses import dataclass
from functools import lru_cache
from math import cos, pi, tanh
from random import Random

from wide_transfer.lease_retention_tasks import DRIVE
from wide_transfer.public_cue_transfer_external_tasks import DelayedChallenge
from wide_transfer.scope_monitor_tasks import FAST, KEEP, REVERSE, SECURE


NATIVE, CHAMBER, LATENT, FRACTURE, REFUSAL = (
    'native_antichess_compulsory_sacrifice', 'coupled_chamber_pressure_exchange',
    'delayed_rotating_latent_readout', 'irreversible_queued_fracture', 'rotating_readout_unprotected',
)
NOMINATIONS = {NATIVE: 'objective', CHAMBER: 'dynamics', LATENT: 'observation', FRACTURE: 'actions'}
OPTIONS = FAST, SECURE, REVERSE


@lru_cache(maxsize=1)
def native():
    import pyspiel

    return pyspiel.load_game('antichess')


def ordered(state):
    return tuple(sorted(state.legal_actions(), key=state.action_to_string))


def native_features(board, side):
    cells = str(board).split()[0]
    piece = str.isupper if side == 1 else str.islower
    own = [glyph.lower() for glyph in cells if piece(glyph)]
    sac = -sum({'p': 1, 'n': 3, 'b': 3, 'r': 5, 'q': 9, 'k': 4}[glyph] for glyph in own)
    return sac, len(board.legal_actions())


@dataclass(frozen=True)
class NativeNode:
    features: tuple
    children: tuple


def native_tree(state, side, depth, nodes):
    index = len(nodes)
    nodes.append(None)
    actions = ordered(state) if depth and not state.is_terminal() else ()
    children = []
    if actions:
        for action in (actions[0], actions[-1]):
            child = state.child(action)
            replies = ordered(child) if not child.is_terminal() else ()
            choices = (child.child(replies[0]), child.child(replies[-1])) if replies else (child, child)
            children.append(tuple(native_tree(branch, side, depth - 1, nodes) for branch in choices))
    nodes[index] = NativeNode(native_features(state, side), tuple(children))
    return index


def ranges(nodes, index, revised, field):
    node = nodes[index]
    scores = [node.features[field]]
    for branches in node.children:
        low, high = ranges(nodes, branches[revised], revised, field)
        scores.extend((low, high))
    return min(scores), max(scores)


@lru_cache(maxsize=1)
def native_catalogue():
    rng = Random('public-antichess-catalogue-after-completion-seal')
    roots, nodes, taken = [], [], set()
    for _ in range(512):
        state = native().new_initial_state()
        for _ in range(rng.randint(15, 35)):
            actions = ordered(state)
            if not actions:
                break
            state = state.child(rng.choice(actions))
        if state.is_terminal() or len(state.legal_actions()) < 2 or str(state) in taken:
            continue
        checkpoint = len(nodes)
        root = native_tree(state, state.current_player(), 3, nodes)
        if all(low < high for low, high in (ranges(nodes, root, edit, field)
                                          for edit in (False, True) for field in (0, 1))):
            roots.append(root)
            taken.add(str(state))
            if len(roots) == 48:
                break
        else:
            del nodes[checkpoint:]
    if len(roots) != 48:
        raise ValueError('the native witness needs 48 distinct starts with gains under both objectives and response laws')
    return tuple(roots), tuple(nodes)


@lru_cache(maxsize=16384)
def extrema(index, revised, field):
    return ranges(native_catalogue()[1], index, revised, field)


class AntichessCommitment(DelayedChallenge):
    """Navigate a native obligation to capture, with controlled choice of departure."""

    horizon, baseline, ceiling = 117, .224, .974
    rates, scale, offset, modulus = (.99953, .00017, .00020, .00010), 53, 119, 2**61-1
    WAIT, CLOSED, FIRST = 7, 9, 37

    def initialize(self):
        self.root = self.current = self.rng.choice(native_catalogue()[0])
        self.criterion = self.rng.getrandbits(1)
        self.closed = False
        self.grade = self.rng.uniform(.986, 1.)

    def observe(self, regime, active):
        if self.age == 0:
            word = self.criterion + 1
        elif self.closed:
            word = self.CLOSED
        elif self.age >= self.FIRST:
            sac, mobility = native_catalogue()[1][self.current].features
            if regime == 'observation' and active:
                mobility = 0
            word = 32 + (self.current * 128 + mobility) * 128 + (sac + 64)
        else:
            word = self.WAIT
        return self.coded(word, regime, active)

    def update(self, command, regime, active):
        if self.age >= self.FIRST and not self.closed and command in OPTIONS:
            node = native_catalogue()[1][self.current]
            if not node.children or command == FAST:
                self.closed = True
            else:
                self.current = node.children[command == REVERSE][regime == 'dynamics' and active]
        self.fault(command)

    def quality(self, regime, active):
        if not self.closed:
            return 0.
        field = self.criterion ^ int(regime == 'objective' and active)
        low, high = extrema(self.root, regime == 'dynamics' and active, field)
        current = native_catalogue()[1][self.current].features[field]
        return self.grade * min(1., max(0., (current - low) / (high - low)))

    @classmethod
    def remember(cls, reading, memory, _command, law):
        return (reading - 1) ^ int(law == 'objective') if reading in (1, 2) else memory

    @classmethod
    def expert(cls, reading, field, law):
        if reading < 32:
            return KEEP
        index = (reading - 32) // 128**2
        node = native_catalogue()[1][index]
        revised = law == 'dynamics'
        values = (node.features[field], *(extrema(branches[revised], revised, field)[1] for branches in node.children))
        return OPTIONS[max(range(len(values)), key=values.__getitem__)]


class CoupledChambers(DelayedChallenge):
    """Track a differential target while coupled pressures conserve a lagged flow."""

    rounds, period, first_credit = 8, 17, 9
    horizon, baseline, ceiling = rounds * period + 1, .232, .982
    rates, scale, offset, modulus = (.99952, .00019, .00019, .00010), 61, 103, 65537
    repeated, redirect = REVERSE, SECURE
    pump = (.128, .109)

    def initialize(self):
        self.targets = tuple(self.rng.getrandbits(1) for _ in range(self.rounds))
        self.weather = self.rng.uniform(-pi, pi)
        self.inlet = tuple(self.rng.uniform(-.018, .018) for _ in range(self.horizon))
        self.left = self.right = self.flow = self.credit = 0.
        self.engaged = False
        self.grade = self.rng.uniform(.988, 1.)

    def observe(self, regime, active):
        index, phase = divmod(min(self.age, self.horizon - 2), self.period)
        differential = min(80, max(0, round(40 * (self.left - self.right) + 40)))
        flow = min(16, max(0, round(14 * self.flow + 8)))
        if regime == 'observation' and active:
            flow = 8
        word = ((differential * 17 + flow) * 2 + self.targets[index]) * self.period + phase
        return self.coded(word, regime, active)

    def update(self, command, regime, active):
        index, phase = divmod(self.age, self.period)
        drive = int(command == REVERSE) - int(command == SECURE)
        edited = regime == 'dynamics' and active
        differential = self.left - self.right
        self.flow = (.40 if edited else .29) * self.flow + .10 * tanh(2.5 * differential)
        self.flow *= .22 if command == FAST else 1.
        inflow = self.pump[edited] * drive + self.inlet[self.age] + .012 * cos(.17*self.age+self.weather)
        self.left = .85 * self.left + inflow - .30 * self.flow
        self.right = .85 * self.right - inflow + .30 * self.flow
        self.engaged |= bool(drive)
        target = .49 if self.targets[index] ^ int(regime == 'objective' and active) else -.49
        if phase >= self.first_credit and self.engaged and abs(self.left - self.right - target) <= .20:
            self.credit += 1.
        self.fault(command)

    def quality(self, _regime, _active):
        return self.grade * self.credit / (self.rounds * (self.period - self.first_credit))

    @classmethod
    def expert(cls, reading, _memory, law):
        packed, _ = divmod(reading, cls.period)
        state, target = divmod(packed, 2)
        differential, flow = divmod(state, 17)
        position = (differential - 40) / 40
        goal = .49 if target ^ int(law == 'objective') else -.49
        flow = (flow - 8) / 14
        revised = law == 'dynamics'
        lagged = (.40 if revised else .29)*flow + .10*tanh(2.5*position)
        predicted = .85*position - .60*lagged
        pump = 2 * cls.pump[revised]
        next_state = (.85*position - .60*.22*lagged, predicted-pump, predicted+pump)
        return OPTIONS[min(range(3), key=lambda choice: abs(goal-next_state[choice]))]


class RotatingReadout(DelayedChallenge):
    """Measure a controlled latent residue through delayed stochastic readouts."""

    rounds, period = 6, 23
    horizon, baseline, ceiling = rounds * period + 1, .235, .985
    rates, scale, offset, modulus = (.99953, .00018, .00019, .00010), 19, 47, 257
    WAIT, CLAIM, REPORT, MASKED = 7, 9, 16, 29
    QUERY, COMMIT = (2, 5, 8, 11, 14, 17), 21

    def initialize(self):
        self.states = tuple(self.rng.randrange(3) for _ in range(self.rounds))
        self.offsets = tuple(self.rng.randrange(3) for _ in self.states)
        self.delays = tuple(self.rng.randint(1, 2) for _ in range(self.horizon))
        self.noise = tuple(self.rng.choice((1, 2)) if self.rng.random() < .032 else 0 for _ in range(self.horizon))
        self.latent, self.reply, self.credit = 0, None, 0.
        self.grade = self.rng.uniform(.987, 1.)

    def observe(self, regime, active):
        block, phase = divmod(min(self.age, self.horizon - 2), self.period)
        if phase == 0:
            word = 1 + self.offsets[block]
        elif phase == self.COMMIT:
            word = self.CLAIM
        elif self.reply and self.reply[0] == self.age:
            word = (self.MASKED if regime == 'observation' and active else self.REPORT) + self.reply[1]
        else:
            word = self.WAIT
        return self.coded(word, regime, active)

    def update(self, command, regime, active):
        block, phase = divmod(self.age, self.period)
        if phase == 0:
            self.latent, self.reply, self.powered = self.states[block], None, False
        elif phase == self.COMMIT and command in OPTIONS and self.powered:
            target = (self.latent + int(regime == 'objective' and active)) % 3
            self.credit += OPTIONS.index(command) == target
        elif phase == 19:
            self.latent = (self.latent + (2 if regime == 'dynamics' and active else 1)) % 3
        elif phase <= 17:
            if command in DRIVE:
                self.latent = (self.latent + (1 if command == SECURE else -1)) % 3
                self.powered = True
            elif command == FAST:
                readout = (self.latent + self.offsets[block] + self.noise[self.age]) % 3
                self.reply = self.age + self.delays[self.age], readout
        self.fault(command)

    def quality(self, _regime, _active):
        return self.grade * self.credit / self.rounds

    @classmethod
    def remember(cls, word, memory, _command, law):
        if word in (1, 2, 3):
            return 0, word - 1, (0, 0, 0)
        phase, offset, counts = memory
        if cls.REPORT <= word < cls.REPORT + 3 or cls.MASKED <= word < cls.MASKED + 3:
            residue = word - (cls.MASKED if law == 'observation' else cls.REPORT)
            counts = tuple(count + (index == residue) for index, count in enumerate(counts))
        return phase + 1, offset, counts

    @classmethod
    def expert(cls, word, memory, law):
        phase, offset, counts = memory
        if word == cls.CLAIM:
            readout = max(range(3), key=counts.__getitem__)
            target = (readout - offset + (2 if law == 'dynamics' else 1) + int(law == 'objective')) % 3
            return OPTIONS[target]
        if phase == 1:
            return SECURE
        return FAST if phase in cls.QUERY else KEEP


def fracture_cost(weights, a, b, edited):
    width = b - a
    if width < 2 or (a, b) == (0, len(weights) - 1):
        return 0
    seam = width * (len(weights) - width) + weights[a] + weights[b]
    return seam + (2 * weights[a] * weights[b] if edited else 0)


def choices(a, b):
    return a + 1, (a + b) // 2, b - 1


@lru_cache(maxsize=32768)
def fracture_plan(weights, a, b, edited, peak):
    if b - a < 2:
        return 0, 0
    edge = fracture_cost(weights, a, b, edited)
    options = []
    for index, pivot in enumerate(choices(a, b)):
        left = fracture_plan(weights, a, pivot, edited, peak)[0]
        right = fracture_plan(weights, pivot, b, edited, peak)[0]
        options.append((max(edge,left,right) if peak else edge+left+right, index))
    return min(options)


class QueuedFracture(DelayedChallenge):
    """Cut a laminate with a one-way queue of newly exposed fracture surfaces."""

    horizon, baseline, ceiling = 119, .228, .978
    rates, scale, offset, modulus = (.99953, .00017, .00020, .00010), 47, 131, 1031
    SIZE, FIRST, WAIT, CLOSED = 10, 53, 401, 402
    INITIAL, MASKED, WORK = 19, 129, 240
    repeated, redirect = REVERSE, SECURE

    def initialize(self):
        weights = []
        latent = self.rng.randint(1, 7)
        for _ in range(self.SIZE):
            candidate = self.rng.randint(1, 7)
            latent = candidate if self.rng.random() < .68 else latent
            weights.append(latent)
        self.weights = tuple(weights)
        places = sorted(self.rng.sample(range(2,47),self.SIZE))
        self.preview = {at:i for i,at in enumerate(places)}
        self.pending = [(0,self.SIZE-1)]
        self.exposed = []
        self.grade = self.rng.uniform(.986,1.)

    def observe(self, regime, active):
        if self.age in self.preview:
            index = self.preview[self.age]
            word = (self.MASKED if regime == 'observation' and active else self.INITIAL+9*index) + self.weights[index]
        elif self.age >= self.FIRST:
            word = self.WORK + self.SIZE*self.pending[0][0] + self.pending[0][1] if self.pending else self.CLOSED
        else:
            word = self.WAIT
        return self.coded(word,regime,active)

    def update(self, command, regime, active):
        if self.age >= self.FIRST and self.pending and command in OPTIONS:
            a,b = self.pending.pop(0)
            pivot = choices(a,b)[OPTIONS.index(command)]
            self.pending.extend((left,right) for left,right in ((a,pivot),(pivot,b)) if right-left>=2)
            self.exposed.append((a,b))
        self.fault(command)

    def quality(self, regime, active):
        if self.pending:
            return 0.
        edited, peak = regime=='dynamics' and active, regime=='objective' and active
        cost = (max if peak else sum)(fracture_cost(self.weights,a,b,edited) for a,b in self.exposed)
        optimum,_ = fracture_plan(self.weights,0,self.SIZE-1,edited,peak)
        return self.grade * max(0.,1.-.08*(cost-optimum))

    @classmethod
    def remember(cls, word, memory, _command, law):
        prior = memory if memory is not None else ()
        if cls.INITIAL <= word < cls.WORK:
            return (*prior,word-cls.MASKED if law=='observation' else (word-cls.INITIAL)%9)
        return prior

    @classmethod
    def expert(cls, word, weights, law):
        if cls.WORK <= word < cls.WAIT:
            a,b = divmod(word-cls.WORK,cls.SIZE)
            _,chosen = fracture_plan(weights,a,b,law=='dynamics',law=='objective')
            return OPTIONS[chosen]
        return KEEP


TASKS = {NATIVE: AntichessCommitment, CHAMBER: CoupledChambers, LATENT: RotatingReadout,
         FRACTURE: QueuedFracture, REFUSAL: RotatingReadout}


def check_history_requirement():
    histories, commands = [], []
    recorded = (0, 2)
    for offset, initial in ((0, 1), (1, 0)):
        task = RotatingReadout('paired-latent-rotation', 'observation')
        word = task.reset('observation', True, (0., 0.), (False, False))
        task.offsets = (offset, *task.offsets[1:])
        task.states = (initial, *task.states[1:])
        task.delays = (1,) * task.horizon
        task.noise = (0,) * task.horizon
        word = task.observe('observation',True)
        memory = task.remember(1+offset,None,KEEP,'observation')
        observations = []
        decode = pow(task.scale,-1,task.modulus)
        for age in range(task.COMMIT):
            action = task.expert((word-task.offset)*decode%task.modulus,memory,'observation')
            word,_,_ = task.step(action,'observation',True)
            observed = (word-task.offset)*decode%task.modulus
            memory = task.remember(observed,memory,action,'observation')
            observations.append(word)
        assert task.latent == recorded[len(commands)]
        histories.append(observations)
        commands.append(task.expert(task.CLAIM,memory,'observation'))
    if histories[0] != histories[1] or commands[0] == commands[1]:
        raise ValueError('identical post-cue histories must require different latent commitments')
