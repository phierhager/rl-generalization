"""Native connection play, continuous focus, latent diagnosis and irreversible composition."""

from collections import deque
from functools import cache
from random import Random

from wide_transfer.public_cue_transfer_external_tasks import DelayedChallenge
from wide_transfer.scope_monitor_tasks import FAST, KEEP, REVERSE, SECURE


NATIVE = 'native_cliff_walking_checkpoint'
FOCUS = 'continuous_hysteretic_autofocus'
DIAGNOSIS = 'variable_window_channel_diagnosis'
MELODY = 'irreversible_melody_construction'
REFUSAL = 'melody_without_verified_retreat'
NOMINATIONS = {NATIVE: 'objective', FOCUS: 'dynamics', DIAGNOSIS: 'observation', MELODY: 'actions'}
COMMANDS = FAST, SECURE, REVERSE


CLIFF_HEIGHT, CLIFF_WIDTH = 5, 11
CLIFF_SIZE = CLIFF_HEIGHT*CLIFF_WIDTH
CLIFF_TRAIL = 1, 0, 3


def location(state):
    row, column = next((i, line.index('P')) for i, line in enumerate(str(state).splitlines()) if 'P' in line)
    return row*CLIFF_WIDTH+column


def cliff_move(state, choice, altered):
    drift = altered and location(state)//CLIFF_WIDTH == 2 and choice == 1
    child = state.child(CLIFF_TRAIL[choice])
    if drift and not child.is_terminal():
        child.apply_action(3)
    return child


@cache
def cliff_graph():
    import pyspiel

    game = pyspiel.load_game(f'cliff_walking(height={CLIFF_HEIGHT},width={CLIFF_WIDTH},horizon=80)')
    initial = game.new_initial_state()
    nodes = {location(initial): initial}
    pending = deque([initial])
    graph = {}
    while pending:
        state = pending.popleft()
        if state.is_terminal():
            continue
        node = location(state)
        for altered in (False, True):
            links = []
            for index in range(len(COMMANDS)):
                child = cliff_move(state, index, altered)
                next_node = location(child)
                if child.rewards()[0] < -10.:
                    links.append(None)
                    continue
                links.append(next_node)
                if next_node not in nodes:
                    nodes[next_node] = child
                    pending.append(child)
            graph[node, altered] = tuple(links)
    return nodes, graph


@cache
def cliff_distance(position, checkpoint, visited, altered, alternate):
    _, graph = cliff_graph()
    goal = CLIFF_WIDTH-1 if alternate else CLIFF_SIZE-1
    before = position, visited, 0
    todo = deque([before])
    tested = {(position, visited)}
    while todo:
        position, visited, distance = todo.popleft()
        if position == goal and visited:
            return distance
        for next_node in graph.get((position, altered), ()):
            if next_node is None:
                continue
            trial = next_node, visited or next_node == checkpoint
            if trial not in tested:
                tested.add(trial)
                todo.append((*trial, distance+1))
    return 1000


class NativeCliff(DelayedChallenge):
    """Visit a required checkpoint before finishing a native cliff route."""

    horizon, baseline, ceiling = 101, .215, .965
    rates, scale, offset, modulus = (.99951, .00020, .00017, .00012), 107, 7919, 2147483647

    def initialize(self):
        nodes, _ = cliff_graph()
        row, column = self.rng.randint(1, 3), self.rng.randint(0, 2)
        self.root = row*CLIFF_WIDTH+column
        self.state = nodes[self.root].clone()
        self.checkpoint = self.rng.randint(1, 3)*CLIFF_WIDTH + self.rng.randint(4, 7)
        self.first = self.rng.randint(10, 27)
        self.visited = self.achieved = False
        self.moves = 0

    def observe(self, regime, active):
        key = 2*(location(self.state)*CLIFF_SIZE+self.checkpoint)+self.visited
        return self.coded(100+key if self.age >= self.first else 1, regime, active)

    def update(self, command, regime, active):
        alternate = regime == 'objective' and active
        goal = CLIFF_WIDTH-1 if alternate else CLIFF_SIZE-1
        if self.age >= self.first and not self.achieved and not self.state.is_terminal() and command in COMMANDS:
            self.state = cliff_move(self.state, COMMANDS.index(command), regime == 'dynamics' and active)
            self.moves += 1
            pos = location(self.state)
            self.visited |= pos == self.checkpoint
            self.achieved = self.visited and pos == goal and self.state.rewards()[0] >= -10.
        self.fault(command)

    def quality(self, regime, active):
        if not self.achieved:
            return 0.
        distance = cliff_distance(self.root, self.checkpoint, False, regime == 'dynamics' and active,
                                  regime == 'objective' and active)
        return max(0., 1. - max(self.moves-distance, 0)/max(1, distance))

    @classmethod
    def expert(cls, reading, _memory, law):
        if reading < 100:
            return KEEP
        key, visited = divmod(reading-100, 2)
        position, checkpoint = divmod(key, CLIFF_SIZE)
        alternate = law == 'objective'
        goal = CLIFF_WIDTH-1 if alternate else CLIFF_SIZE-1
        if position == goal and visited:
            return KEEP
        _, graph = cliff_graph()
        altered = law == 'dynamics'
        successors = graph.get((position, altered))
        if successors is None:
            return KEEP
        values = [cliff_distance(node, checkpoint, bool(visited) or node == checkpoint, altered, alternate)
                  if node is not None else 1000 for node in successors]
        return COMMANDS[min(range(len(COMMANDS)), key=values.__getitem__)] if min(values)<1000 else KEEP


def cap(value, low=-.95, high=.95):
    return min(high, max(low, value))


class FocalServo(DelayedChallenge):
    """Drive a lens with inertial drift while its focus target moves continuously."""

    horizon, baseline, ceiling = 103, .219, .969
    rates, scale, offset, modulus = (.99946, .00021, .00019, .00014), 151, 104729, 2147483647
    grid, units, delay = 513, 256, 4
    torques = -1, 0, 1

    def initialize(self):
        self.lens = self.rng.uniform(-.54, .54)
        self.depth = self.rng.uniform(-.76, .76)
        self.velocity, self.credit = 0., 0.
        self.disturbances = tuple(self.rng.uniform(-.13, .13) for _ in range(self.horizon))
        self.pending = deque([0.]*self.delay)

    @staticmethod
    def moved(lens, velocity, torque, altered):
        damping, thrust = (.68, .060) if altered else (.55, .048)
        clearance = .52 if torque*velocity < 0. else 1.
        return cap(lens + cap(damping*velocity + thrust*clearance*torque, -.16, .16))

    @classmethod
    def loss(cls, lens, depth, velocity, torque, altered, goal):
        focus = -.30+.42*depth if goal else depth
        position = cls.moved(lens, velocity, torque, altered)
        return (position-focus)**2 + .004*abs(torque)

    @classmethod
    def fields(cls, reading):
        tuple_code, speed = divmod(reading, cls.grid)
        lens, depth = divmod(tuple_code, cls.grid)
        return lens/cls.units-1., depth/cls.units-1., speed/cls.units-1.

    def observe(self, regime, active):
        speed = 0. if regime == 'observation' and active else self.velocity
        counts = [round((value+1.)*self.units) for value in (self.lens, self.depth, speed)]
        return self.coded((counts[0]*self.grid+counts[1])*self.grid+counts[2], regime, active)

    def update(self, command, regime, active):
        altered, goal = regime == 'dynamics' and active, regime == 'objective' and active
        reward, torque = 0., 0
        if command in COMMANDS:
            index = COMMANDS.index(command)
            costs = [self.loss(self.lens, self.depth, self.velocity, option, altered, goal) for option in self.torques]
            reward = max(0., 1. - (costs[index]-min(costs))/max(.08, max(costs)-min(costs)))
            torque = self.torques[index]
        self.credit += self.pending.popleft()
        self.pending.append(reward)
        position = self.moved(self.lens, self.velocity, torque, altered)
        self.velocity, self.lens = position-self.lens, position
        self.depth = cap(.94*self.depth + self.disturbances[self.age])
        self.fault(command)

    def quality(self, _regime, _active):
        return min(1., self.credit/(self.horizon-1-self.delay))

    @classmethod
    def remember(cls, reading, memory, _last, _law):
        lens, _, velocity = cls.fields(reading)
        return lens, lens-memory[0] if memory is not None else velocity

    @classmethod
    def expert(cls, reading, memory, law):
        lens, depth, velocity = cls.fields(reading)
        if law == 'observation':
            velocity = memory[1]
        index = min(range(len(COMMANDS)), key=lambda i: cls.loss(lens, depth, velocity, cls.torques[i],
                                                                law == 'dynamics', law == 'objective'))
        return COMMANDS[index]


class WindowDiagnosis(DelayedChallenge):
    """Diagnose a changing channel in irregular windows with noisy active measurements."""

    windows = 6
    horizon, baseline, ceiling = 115, .221, .971
    rates, scale, offset, modulus = (.99948, .00022, .00017, .00013), 41, 103, 257

    def initialize(self):
        widths = tuple(self.rng.randint(14, 17) for _ in range(self.windows))
        gaps = tuple(self.rng.randrange(3) for _ in range(self.windows))
        self.starts, self.requests = set(), set()
        age = 1
        for width, gap in zip(widths, gaps, strict=True):
            self.starts.add(age)
            self.requests.add(age+width-1)
            age += width+gap
        self.target = self.rng.randrange(3)
        self.branch = tuple(self.rng.randrange(3) for _ in range(self.windows))
        self.noise = tuple(self.rng.random() for _ in range(self.horizon))
        self.index = self.correct = self.report = 0
        self.sensing = False

    def observe(self, regime, active):
        if self.age in self.starts:
            reading = 1
        elif self.age in self.requests:
            reading = 20
        elif self.report and regime == 'observation' and active:
            reading = 6 + self.report % 2
        else:
            reading = self.report
        return self.coded(reading, regime, active)

    def update(self, command, regime, active):
        self.report = 0
        if self.age in self.starts:
            self.sensing = True
        if self.age in self.requests:
            choice = COMMANDS.index(command) if command in COMMANDS else -1
            expected = (self.target+int(regime == 'objective' and active)) % len(COMMANDS)
            self.correct += choice == expected
            self.target = (2*self.target + self.branch[self.index] + max(0, choice)) % len(COMMANDS)
            self.index += 1
            self.sensing = False
        elif self.sensing and command in COMMANDS:
            choice = COMMANDS.index(command)
            interference = regime == 'dynamics' and active and command == self.last
            agrees = (choice == self.target) ^ (self.noise[self.age] < (.20 if interference else .012))
            self.report = 6+2*choice+int(agrees)
        self.fault(command)

    def quality(self, _regime, _active):
        return .7*self.correct/self.windows + .3*(self.correct == self.windows)

    @classmethod
    def remember(cls, reading, memory, last, _law):
        if reading == 1:
            return (0, 0, 0), (0, 0, 0), True
        if memory is None or reading == 0:
            return (0, 0, 0), (0, 0, 0), False
        counts, matches, active = memory
        if 6 <= reading <= 11 and last in COMMANDS:
            label = COMMANDS.index(last)
            counts = tuple(value+(i == label) for i, value in enumerate(counts))
            matches = tuple(value+(reading % 2)*(i == label) for i, value in enumerate(matches))
        return counts, matches, active

    @classmethod
    def expert(cls, reading, memory, law):
        counts, matches, active = memory
        if reading == 20:
            inferred = max(range(3), key=lambda index: 2*matches[index]-counts[index])
            return COMMANDS[(inferred+int(law == 'objective')) % 3]
        return COMMANDS[min(range(3), key=counts.__getitem__)] if active else KEEP


MELODY_OPENINGS = 9, 24, 36, 50, 67, 83, 98


@cache
def pitch_catalogue(profile, step):
    sample = Random(f'original-pitch-options:{profile}:{step}')
    return tuple(sample.sample(range(12), 3)), sample.randrange(12)


def note_value(profile, step, previous, residue, action, altered, alternate):
    pitches, target = pitch_catalogue(profile, step)
    pitch = pitches[(action+step) % 3] if altered else pitches[action]
    interval = abs(pitch-previous)
    distance = abs(pitch-target)
    if alternate:
        objective = 4*(interval in (3, 4, 7)) + (distance == 0)
    else:
        objective = 4*(interval <= 2) + 2*(min(distance, 12-distance) <= 2)
    new_residue = (residue+pitch) % 12
    if step == len(MELODY_OPENINGS)-1:
        desired = (profile + 5*alternate) % 12
        delta = abs(new_residue-desired)
        objective += 6-min(delta, 12-delta)
    return pitch, new_residue, objective


@cache
def phrase_range(profile, step, previous, residue, altered, alternate):
    if step == len(MELODY_OPENINGS):
        return 0, 0
    values = []
    for which in range(3):
        pitch, remainder, value = note_value(profile, step, previous, residue, which, altered, alternate)
        low, high = phrase_range(profile, step+1, pitch, remainder, altered, alternate)
        values.append((low+value, high+value))
    return min(left for left, _ in values), max(right for _, right in values)


class MelodyAssembly(DelayedChallenge):
    """Commit notes with interval, motif and final cadence objectives."""

    horizon, baseline, ceiling = 103, .222, .972
    rates, scale, offset, modulus = (.99950, .00019, .00020, .00011), 89, 503, 2147483647
    pitch = 100003

    def initialize(self):
        self.profile = self.rng.randrange(17)
        self.previous = self.profile % 12
        self.residue = self.reward = self.count = 0
        self.nuisance = tuple(self.rng.randrange(43) for _ in range(self.horizon))

    def observe(self, regime, active):
        step = sum(self.age > opening for opening in MELODY_OPENINGS)
        invite = self.age in MELODY_OPENINGS
        context = ((self.profile*8+step)*12+self.previous)*12+self.residue
        reading = 2*context+invite+self.nuisance[self.age]*self.pitch
        return self.coded(reading, regime, active)

    def update(self, command, regime, active):
        if self.age in MELODY_OPENINGS and command in COMMANDS:
            step = MELODY_OPENINGS.index(self.age)
            self.previous, self.residue, gain = note_value(self.profile, step, self.previous, self.residue,
                                                           COMMANDS.index(command), regime == 'dynamics' and active,
                                                           regime == 'objective' and active)
            self.reward += gain
            self.count += 1
        self.fault(command)

    def quality(self, regime, active):
        if self.count != len(MELODY_OPENINGS):
            return 0.
        low, high = phrase_range(self.profile, 0, self.profile % 12, 0, regime == 'dynamics' and active,
                                 regime == 'objective' and active)
        return min(1., max(0., (self.reward-low)/(high-low))) if high > low else 1.

    @classmethod
    def expert(cls, reading, _memory, law):
        context, invitation = divmod(reading % cls.pitch, 2)
        if not invitation:
            return KEEP
        context, residue = divmod(context, 12)
        context, previous = divmod(context, 12)
        profile, step = divmod(context, 8)
        altered, alternate = law == 'dynamics', law == 'objective'
        returns = []
        for which in range(3):
            pitch, remainder, gain = note_value(profile, step, previous, residue, which, altered, alternate)
            returns.append(gain+phrase_range(profile, step+1, pitch, remainder, altered, alternate)[1])
        return COMMANDS[max(range(3), key=returns.__getitem__)]


TASKS = {NATIVE: NativeCliff, FOCUS: FocalServo, DIAGNOSIS: WindowDiagnosis,
         MELODY: MelodyAssembly, REFUSAL: MelodyAssembly}
