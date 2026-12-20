"""Later-selected mechanisms for protected selective sensing and change recovery."""

from functools import cache
from itertools import permutations, product
from math import exp, tanh
from random import Random

from wide_transfer.live_checked_representation_external_dynamics import PublicReadout, clip, quantize
from wide_transfer.scope_monitor_tasks import FAST, KEEP, REVERSE, SECURE


WEB = 'continuous_capstan_web_tension'
BURSTS = 'stochastic_censored_renewal_dispersion'
RELAY = 'irreversible_bottleneck_relay_assignment'
NATIVE = 'native_cribbage_public_pegging'
REFUSAL = 'relay_without_attested_retreat'
NOMINATIONS = {WEB: 'dynamics', BURSTS: 'observation', RELAY: 'objective', NATIVE: 'actions'}
COMMANDS = KEEP, SECURE, REVERSE, FAST


class CapstanWeb(PublicReadout):
    """Track the tension of a moving web with growing radius and nonlinear grip."""

    horizon, baseline, ceiling = 141, .229, .979
    rates = .99952, .00018, .00019, .00011
    scale, offset, modulus = 59, 461, 1_000_003
    tensions = (.29, .43, .57)
    velocities = (.30, .45, .60)
    levels = (.32, .58, .82, .02)
    bins = 23, 13, 25

    def initialize(self):
        self.strain, self.radius, self.speed = .42, .56, .4
        self.credit, self.powered = 0., False
        self.load = []
        setting, feed = self.rng.randrange(3), self.rng.randrange(3)
        for _ in range(self.horizon):
            if self.rng.random() < .092:
                setting = self.rng.randrange(3)
            if self.rng.random() < .069:
                feed = self.rng.randrange(3)
            self.load.append((setting, feed, self.rng.uniform(-.009, .009), self.rng.uniform(.987, 1.)))

    @classmethod
    def response(cls, strain, radius, speed, feed, command, law, jitter=0.):
        ratio = .58 if law == 'dynamics' else .82
        target_speed = (cls.levels[COMMANDS.index(command)] / radius) if command in COMMANDS else 0.
        speed = clip(.58 * speed + .42 * target_speed, 0., 1.6)
        web_travel = radius * speed * (.71 + .29 * tanh(1.5 + 3. * ratio * strain))
        stretch = .77 * strain + .23 * .43 + .65 * (web_travel - cls.velocities[feed]) + jitter
        radius = min(1., radius + .0027 * max(.05, web_travel))
        return clip(stretch), radius, speed

    @classmethod
    def cost(cls, strain, goal):
        return (strain - goal) ** 2 + .10 * max(0., strain - .72) ** 2

    def observe(self, regime, active):
        setting, feed, _, _ = self.load[self.age]
        a, b, c = self.bins
        raw = ((((setting * 3 + feed) * a) + quantize(self.strain, a)) * b
               + quantize(self.radius, b, .56, 1.)) * c + quantize(self.speed, c, 0., 1.6)
        return self.coded(raw, regime, active)

    def update(self, command, regime, active):
        law = regime if active else 'stationary'
        setting, feed, disturbance, grade = self.load[self.age]
        self.strain, self.radius, self.speed = self.response(self.strain, self.radius, self.speed, feed,
                                                           command, law, disturbance)
        self.powered |= command != KEEP
        goal = self.tensions[(setting + (law == 'objective')) % len(self.tensions)]
        self.credit += grade * exp(-3.8 * self.cost(self.strain, goal))
        self.fault(command)

    def quality(self, _regime, _active):
        return self.credit / (self.horizon - 1) if self.powered else 0.

    @classmethod
    def expert(cls, reading, _memory, law):
        a, b, c = cls.bins
        rest, speed = divmod(reading, c)
        rest, radius = divmod(rest, b)
        setting_feed, strain = divmod(rest, a)
        setting, feed = divmod(setting_feed, 3)
        goal = cls.tensions[(setting + (law == 'objective')) % len(cls.tensions)]
        values = tuple(cls.response(strain / (a - 1), .56 + .44 * radius / (b - 1),
                                    1.6 * speed / (c - 1), feed, command, law) for command in COMMANDS)
        state_cost = [cls.cost(state[0], goal) + .35 * min(cls.cost(cls.response(*state, feed, second, law)[0], goal)
                                                           for second in COMMANDS) for state in values]
        return COMMANDS[min(range(len(COMMANDS)), key=state_cost.__getitem__)]


class RenewalDispersion(PublicReadout):
    """Use censored renewal intervals to distinguish bursty arrivals from regular arrivals."""

    lots, period = 7, 23
    horizon, baseline, ceiling = lots * period + 1, .233, .983
    rates = .99953, .00019, .00018, .00010
    scale, offset, modulus = 41, 97, 257
    ranges = ((4, 4, 5, 5), (1, 1, 1, 15))
    dropout = .025

    def initialize(self):
        self.lanes = []
        for _ in range(self.lots):
            mode = self.rng.getrandbits(1)
            commit = self.rng.randrange(18, 21)
            draws = tuple(self.rng.randrange(4) for _ in range(self.period))
            paths = []
            for speeds in self.ranges:
                now, arrivals = 0, []
                for index in draws:
                    now += speeds[index]
                    if now >= commit:
                        break
                    arrivals.append(now)
                paths.append(frozenset(arrivals))
            self.lanes.append((mode, commit, paths, self.rng.getrandbits(1), self.rng.uniform(.986, 1.)))
        self.censor = [self.rng.random() < self.dropout for _ in range(self.horizon)]
        self.report, self.credit = 0, 0.

    def observe(self, regime, active):
        lot, time = divmod(min(self.age, self.horizon - 2), self.period)
        _, commit, _, _, _ = self.lanes[lot]
        if time == 0:
            raw = 0
        elif time == commit:
            raw = 7
        elif time > commit:
            raw = 8
        else:
            report = self.report
            if active and regime == 'observation' and report:
                report = 3 - report
            raw = 2 + report
        return self.coded(raw, regime, active)

    def update(self, command, regime, active):
        lot, time = divmod(self.age, self.period)
        mode, commit, streams, polarity, grade = self.lanes[lot]
        law = regime if active else 'stationary'
        source = mode ^ (law == 'dynamics')
        if time == commit:
            self.credit += grade * (command == (SECURE, REVERSE)[mode ^ (law == 'objective')])
        if command == FAST and time + 1 in streams[source] and not self.censor[self.age]:
            self.report = 1 + (polarity ^ (source * ((time + 1) % 2)))
        else:
            self.report = 0
        self.fault(command)

    def quality(self, _regime, _active):
        return self.credit / self.lots

    @classmethod
    def remember(cls, reading, memory, _last, _law):
        if reading == 0 or memory is None:
            return 0, ()
        age, arrivals = memory
        return age + 1, (*arrivals, age + 1) if 3 <= reading <= 5 else arrivals

    @classmethod
    def expert(cls, reading, memory, law):
        if reading == 7:
            _, arrivals = memory
            # A regular renewal cannot appear before four ticks or after tick fifteen without an earlier arrival.
            # Refractory gaps of four or five indicate the regular source.
            short = bool(arrivals and arrivals[0] <= 3) or any(b - a <= 3 for a, b in zip(arrivals, arrivals[1:]))
            regular = bool(arrivals and 4 <= arrivals[0] <= 5) and not short
            mode = int(not regular) ^ (law == 'dynamics') ^ (law == 'objective')
            return (SECURE, REVERSE)[mode]
        return KEEP if reading == 8 else FAST


@cache
def relay_matrix(template, people, stages):
    people = tuple(permutations(range(4)))[people]
    stages = tuple(permutations(range(4)))[stages]
    raw = ((.98, .77, .14, .12), (.12, .98, .77, .14), (.14, .12, .98, .77), (.77, .14, .12, .26))
    return tuple(tuple(raw[row][column] + .008 * ((3 * template + 4 * row + 2 * column) % 5 - 2)
                       for column in people) for row in stages)


@cache
def relay_score(descriptor, program, law):
    strengths = relay_matrix(*descriptor)
    merits = [strengths[stage][person] for stage, person in enumerate(program)]
    if not merits or len(set(program)) != len(program):
        return 0.
    if law == 'objective':
        return min(merits)
    return sum(merits) - (.035 if law == 'dynamics' else .003) * sum(abs(a - b) for a, b in zip(program, program[1:]))


@cache
def relay_best(descriptor, prefix, law):
    remaining = tuple(person for person in range(4) if person not in prefix)
    return max((prefix + suffix for suffix in permutations(remaining)), key=lambda plan: relay_score(descriptor, plan, law))


class BottleneckRelay(PublicReadout):
    """Assign a shared crew irreversibly to overlapping legs before terminal scoring."""

    lots, period = 7, 19
    horizon, baseline, ceiling = lots * period + 1, .238, .988
    rates = .99951, .00019, .00020, .00010
    scale, offset, modulus = 53, 367, 1_000_003

    def initialize(self):
        self.schedule, self.selected, self.credit = {}, {}, 0.
        for lot in range(self.lots):
            descriptor = self.rng.randrange(5), self.rng.randrange(24), self.rng.randrange(24)
            grade = self.rng.uniform(.986, 1.)
            for stage, time in enumerate(sorted(self.rng.sample(range(1, self.period - 1), 4))):
                self.schedule[lot * self.period + time] = lot, descriptor, stage, grade

    def observe(self, regime, active):
        entry = self.schedule.get(self.age)
        if entry is None:
            return self.coded(0, regime, active)
        lot, (matrix, people, stages), stage, _ = entry
        mask = sum(1 << person for person in self.selected.get(lot, ()))
        raw = 1 + 16 * (4 * ((24 * matrix + people) * 24 + stages) + stage) + mask
        return self.coded(raw, regime, active)

    def update(self, command, regime, active):
        law = regime if active else 'stationary'
        entry = self.schedule.get(self.age)
        if entry is not None:
            lot, descriptor, stage, grade = entry
            program = self.selected.setdefault(lot, [])
            if command in COMMANDS and len(program) == stage:
                assigned = COMMANDS.index(command)
                if assigned not in program:
                    program.append(assigned)
            if stage == 3 and len(program) == 4:
                ours = relay_score(descriptor, tuple(program), law)
                ideal = relay_score(descriptor, relay_best(descriptor, (), law), law)
                self.credit += grade * ours / ideal
        self.fault(command)

    def quality(self, _regime, _active):
        return self.credit / self.lots

    @classmethod
    def remember(cls, reading, memory, last, _law):
        latest, prefix = memory if memory is not None else (None, ())
        if latest is not None and last in COMMANDS:
            chosen = COMMANDS.index(last)
            if chosen not in prefix:
                prefix = (*prefix, chosen)
        if reading == 0:
            return None, prefix
        fixed, _ = divmod(reading - 1, 16)
        scenario, stage = divmod(fixed, 4)
        matrix, stages = divmod(scenario, 24)
        matrix, people = divmod(matrix, 24)
        return ((matrix, people, stages), stage), () if stage == 0 else prefix

    @classmethod
    def expert(cls, reading, memory, law):
        entry, prefix = memory
        if entry is None:
            return KEEP
        descriptor, stage = entry
        if len(prefix) != stage:
            return KEEP
        return COMMANDS[relay_best(descriptor, prefix, law)[stage]]


@cache
def cribbage_game():
    import pyspiel

    return pyspiel.load_game('cribbage')


def cribbage_packet(index):
    random = Random(f'selective-serial-cribbage-packet:{index}')
    state = cribbage_game().new_initial_state()
    for _ in range(12):
        state.apply_action(random.choice(state.legal_actions()))
    for _ in range(2):
        state.apply_action(random.choice(state.legal_actions()))
    state.apply_action(random.choice(state.legal_actions()))
    return state


def peg(state, choice):
    options = state.legal_actions()
    state.apply_action(options[choice * (len(options) - 1) // 2])


def native_points(state):
    scores = next(line.split()[1:] for line in state.to_string().splitlines() if line.startswith('Scores: '))
    return tuple(map(int, scores))


@cache
def native_merits(index, law):
    start = cribbage_packet(index)
    player = start.current_player()
    scores = []
    for first, next_choice in product(range(3), repeat=2):
        state = start.clone()
        peg(state, first)
        acted = False
        for step in range(20):
            if state.is_terminal() or state.is_chance_node():
                break
            if state.current_player() == player and not acted:
                peg(state, next_choice)
                acted = True
            else:
                options = state.legal_actions()
                high = law == 'dynamics' if state.current_player() != player else step % 2 == 0
                state.apply_action(options[-1] if high else options[0])
        else:
            raise ValueError('the native pegging episode must reach its next round or terminal score')
        points = native_points(state)
        scores.append(points[player] - (1.5 if law == 'objective' else .22) * points[1 - player])
    best = max(scores)
    return tuple(exp(-.25 * (best - value)) for value in scores)


class PublicCribbage(PublicReadout):
    """Select two contingent pegging commands on native open-hand packets."""

    lots, period = 12, 11
    horizon, baseline, ceiling = lots * period + 1, .222, .972
    rates = .99952, .00019, .00018, .00011
    scale, offset, modulus = 71, 519, 65537
    options = SECURE, REVERSE, FAST

    def initialize(self):
        self.schedule, self.leads, self.credit = {}, {}, 0.
        for lot in range(self.lots):
            index, weight = self.rng.randrange(192), self.rng.uniform(.985, 1.)
            lead, turn = self.rng.randrange(1, 4), self.rng.randrange(6, 10)
            self.schedule[lot * self.period + lead] = lot, index, False, weight
            self.schedule[lot * self.period + turn] = lot, index, True, weight

    def observe(self, regime, active):
        entry = self.schedule.get(self.age)
        raw = 0
        if entry is not None:
            lot, index, following, _ = entry
            raw = 1 + index if not following else 200 + 4 * index + self.leads.get(lot, 3)
        return self.coded(raw, regime, active)

    def update(self, command, regime, active):
        law = regime if active else 'stationary'
        entry = self.schedule.get(self.age)
        if entry is not None and command in self.options:
            lot, index, following, weight = entry
            option = self.options.index(command)
            if not following:
                self.leads[lot] = option
            elif lot in self.leads:
                self.credit += weight * native_merits(index, law)[3 * self.leads[lot] + option]
        self.fault(command)

    def quality(self, _regime, _active):
        return self.credit / self.lots

    @classmethod
    def expert(cls, reading, _memory, law):
        if 1 <= reading <= 192:
            scores = native_merits(reading - 1, law)
            return cls.options[max(range(9), key=scores.__getitem__) // 3]
        if reading >= 200:
            packet, lead = divmod(reading - 200, 4)
            if lead < 3:
                values = native_merits(packet, law)[3 * lead:3 * lead + 3]
                return cls.options[max(range(3), key=values.__getitem__)]
        return KEEP


TASKS = {WEB: CapstanWeb, BURSTS: RenewalDispersion, RELAY: BottleneckRelay,
         NATIVE: PublicCribbage, REFUSAL: BottleneckRelay}
