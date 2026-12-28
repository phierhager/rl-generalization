"""First-assessment buffer chemistry, censored inspection, bracing and delayed board play."""

from functools import cache
from itertools import product
from math import exp, log, log10

from wide_transfer.live_checked_representation_external_dynamics import PublicReadout, clip, quantize
from wide_transfer.scope_monitor_tasks import FAST, KEEP, REVERSE, SECURE


BUFFER = 'continuous_buffer_titration'
INSPECTION = 'latent_selectivity_censored_inspection'
BRACING = 'irreversible_compliance_bracing'
NATIVE = 'native_latent_board_commitment'
REFUSAL = 'compliance_bracing_without_attested_retreat'
NOMINATIONS = {BUFFER: 'dynamics', INSPECTION: 'observation', BRACING: 'objective', NATIVE: 'actions'}
COMMANDS = SECURE, REVERSE, FAST


class BufferTitration(PublicReadout):
    """Meter slow titrant delivery and regulate pH through a continuous buffer equilibrium."""

    horizon, warmup, baseline, ceiling = 133, 8, .227, .977
    rates = .99952, .00019, .00019, .00010
    scale, offset, modulus = 107, 419, 1_000_003
    feeds, doses = (.42, .50, .58), (-.21, .21, 0.)
    bins = 41

    def initialize(self):
        stream = self.rng
        self.fraction, self.valve, self.pending = stream.uniform(.42, .58), 0., 0.
        self.credit, self.powered = 0., False
        self.conditions = []
        feed, target = stream.randrange(3), stream.randrange(3)
        for _ in range(self.horizon):
            if stream.random() < .037:
                feed = stream.randrange(3)
            if stream.random() < .027:
                target = stream.randrange(3)
            self.conditions.append((feed, target, stream.uniform(-.008, .008), stream.uniform(.988, 1.)))

    @staticmethod
    def ph(fraction):
        return 6.8 + log10((1. - fraction) / fraction)

    @classmethod
    def response(cls, fraction, valve, command, feed, jitter, law):
        retention = .47 if law == 'dynamics' else .23
        valve = retention * valve + (1. - retention) * command
        mixed = clip(cls.feeds[feed] + valve + jitter, .10, .90)
        return .49 * fraction + .51 * mixed, valve

    @classmethod
    def goal(cls, feed, target, law):
        return cls.ph(cls.feeds[feed] + cls.doses[(target + (law == 'objective')) % 3])

    def observe(self, regime, active):
        feed, target, _, _ = self.conditions[self.age]
        state = 3 * feed + target
        for value, low, high in ((self.fraction, .10, .90), (self.valve, -.21, .21), (self.pending, -.21, .21)):
            state = self.bins * state + quantize(value, self.bins, low, high)
        return self.coded(state, regime, active)

    def update(self, command, regime, active):
        law = regime if active else 'stationary'
        feed, target, jitter, grade = self.conditions[self.age]
        self.fraction, self.valve = self.response(self.fraction, self.valve, self.pending, feed, jitter, law)
        self.pending = self.doses[COMMANDS.index(command)] if command in COMMANDS else 0.
        self.powered |= command in COMMANDS
        if self.powered and self.age >= self.warmup:
            error = self.ph(self.fraction) - self.goal(feed, target, law)
            self.credit += grade * exp(-2.0 * error * error)
        self.fault(command)

    def quality(self, _regime, _active):
        return self.credit / (self.horizon - 1 - self.warmup)

    @classmethod
    def expert(cls, reading, _memory, law):
        tail = []
        for low, high in ((-.21, .21), (-.21, .21), (.10, .90)):
            reading, level = divmod(reading, cls.bins)
            tail.append(low + (high - low) * level / (cls.bins - 1))
        pending, valve, fraction = tail
        feed, target = divmod(reading, 3)
        fraction, valve = cls.response(fraction, valve, pending, feed, 0., law)
        goal = cls.goal(feed, target, law)
        return min(COMMANDS, key=lambda action: abs(cls.ph(
            cls.response(fraction, valve, cls.doses[COMMANDS.index(action)], feed, 0., law)[0]) - goal))


class SelectiveInspection(PublicReadout):
    """Read a sensor whose probability of reporting depends on the latent class and the probe."""

    lots, period = 9, 15
    horizon, baseline, ceiling = lots * period + 1, .234, .984
    rates = .99952, .00019, .00018, .00011
    scale, offset, modulus = 59, 113, 257
    sensors = SECURE, REVERSE

    def initialize(self):
        self.schedule, self.credit, self.report = {}, 0., 0
        for lot in range(self.lots):
            start = lot * self.period + self.rng.randrange(2, 5)
            deadline = start + self.rng.randrange(7, 10)
            specimen = self.rng.randrange(3), self.rng.randrange(3), self.rng.getrandbits(1)
            grade = self.rng.uniform(.987, 1.)
            for clock in range(start, deadline + 1):
                stage = 0 if clock == start else 2 if clock == deadline else 1
                self.schedule[clock] = stage, specimen, self.rng.random(), grade

    @classmethod
    def reporting(cls, specimen, probe, law):
        selectivity = 1 - probe if law == 'observation' else probe
        noise = .076 if law == 'dynamics' else .037
        return 1. - noise if specimen == selectivity else noise

    def observe(self, regime, active):
        entry = self.schedule.get(self.age)
        if entry is None:
            reading = 0
        else:
            stage, (_, target, _), _, _ = entry
            reading = 1 + target if stage == 0 else 4 + self.report + 4 * (stage - 1)
        return self.coded(reading, regime, active)

    def update(self, command, regime, active):
        law = regime if active else 'stationary'
        entry = self.schedule.get(self.age)
        self.report = 0
        if entry is not None:
            stage, (specimen, target, label), noise, grade = entry
            if stage < 2 and command in self.sensors:
                probability = self.reporting(specimen, self.sensors.index(command), law)
                self.report = 2 + label if noise < probability else 1
            if stage == 2 and command in COMMANDS:
                expected = (specimen + target + (law == 'objective')) % 3
                self.credit += grade * (1. if command == COMMANDS[expected] else .06)
        self.fault(command)

    def quality(self, _regime, _active):
        return self.credit / self.lots

    @classmethod
    def remember(cls, reading, previous, command, law):
        if 1 <= reading <= 3:
            return reading - 1, (0., 0., 0.), (0, 0)
        target, likelihood, tests = previous if previous is not None else (0, (0., 0., 0.), (0, 0))
        if reading in (5, 6, 7, 9, 10, 11) and command in cls.sensors:
            probe = cls.sensors.index(command)
            visible = reading in (6, 7, 10, 11)
            chances = tuple(cls.reporting(kind, probe, law) for kind in range(3))
            likelihood = tuple(score + log(chance if visible else 1. - chance)
                               for score, chance in zip(likelihood, chances, strict=True))
            tests = tuple(total + (sensor == probe) for sensor, total in enumerate(tests))
        return target, likelihood, tests

    @classmethod
    def expert(cls, reading, memory, law):
        target, likelihood, tests = memory
        if reading >= 8:
            kind = max(range(3), key=likelihood.__getitem__)
            return COMMANDS[(kind + target + (law == 'objective')) % 3]
        return cls.sensors[int(tests[0] > tests[1])] if reading else KEEP


BRACE_SLOTS = 5
COMPLETIONS = tuple(product(range(3), repeat=BRACE_SLOTS))
BRACE_DIRECTIONS = (
    ((1., .03), (.04, 1.), (.60, .55)),
    ((1., -.08), (-.12, 1.), (.52, -.61)),
    ((1., .17), (.19, 1.), (.62, .53)),
    ((1., -.12), (-.08, 1.), (.59, -.61)),
    ((1., .07), (.10, 1.), (.51, .64)),
)


@cache
def compliance(template, order, plan, law):
    first, cross, second = 1.18 + .05 * template, .12, 1.24 - .05 * template
    for slot, action in enumerate(plan):
        if action == len(COMMANDS):
            continue
        joint = (slot + order) % BRACE_SLOTS
        x, y = BRACE_DIRECTIONS[joint][action]
        stiffness = .63 + .10 * ((template + 3 * joint) % 5)
        if law == 'dynamics' and joint in (1, 3):
            stiffness *= .54
        first, cross, second = first + stiffness * x*x, cross + stiffness * x*y, second + stiffness * y*y
    x, y = (.065, 1.) if law == 'objective' else (1., .085)
    return (second * x*x - 2. * cross * x*y + first * y*y) / (first * second - cross * cross)


@cache
def best_bracing(template, order, prefix, law):
    completions = (plan for plan in COMPLETIONS if plan[:len(prefix)] == prefix)
    return min(completions, key=lambda plan: compliance(template, order, plan, law))


class ComplianceBracing(PublicReadout):
    """Commit braces before terminal loading, changing the full stiffness matrix."""

    lots, period = 7, 21
    horizon, baseline, ceiling = lots * period + 1, .239, .989
    rates = .99952, .00020, .00018, .00010
    scale, offset, modulus = 127, 653, 1_000_003
    code_range = 5**BRACE_SLOTS

    def initialize(self):
        self.schedule, self.plans, self.credit = {}, {}, 0.
        for lot in range(self.lots):
            template, order = self.rng.randrange(4), self.rng.randrange(BRACE_SLOTS)
            instants = sorted(self.rng.sample(range(2, self.period - 3), BRACE_SLOTS))
            grade = self.rng.uniform(.987, 1.)
            for stage, instant in enumerate(instants):
                self.schedule[lot * self.period + instant] = lot, template, order, stage, grade
            self.schedule[(lot + 1) * self.period - 1] = lot, template, order, BRACE_SLOTS, grade

    def observe(self, regime, active):
        entry = self.schedule.get(self.age)
        reading = 0
        if entry is not None:
            lot, template, order, stage, _ = entry
            if stage < BRACE_SLOTS:
                code = sum(action * 5**slot for slot, action in enumerate(self.plans.get(lot, ())))
                reading = 1 + self.code_range * (BRACE_SLOTS * (BRACE_SLOTS * template + order) + stage) + code
        return self.coded(reading, regime, active)

    def update(self, command, regime, active):
        law = regime if active else 'stationary'
        entry = self.schedule.get(self.age)
        if entry is not None:
            lot, template, order, stage, grade = entry
            plan = self.plans.setdefault(lot, [])
            if stage < BRACE_SLOTS:
                plan.append(COMMANDS.index(command) if command in COMMANDS else len(COMMANDS))
            else:
                unbraced = compliance(template, order, (), law)
                optimum = compliance(template, order, best_bracing(template, order, (), law), law)
                achieved = compliance(template, order, tuple(plan), law)
                self.credit += grade * ((unbraced - achieved) / (unbraced - optimum))**2
        self.fault(command)

    def quality(self, _regime, _active):
        return self.credit / self.lots

    @classmethod
    def expert(cls, reading, _memory, law):
        if reading == 0:
            return KEEP
        index, code = divmod(reading - 1, cls.code_range)
        profile, stage = divmod(index, BRACE_SLOTS)
        template, order = divmod(profile, BRACE_SLOTS)
        prefix = tuple((code // 5**slot) % 5 for slot in range(stage))
        if len(COMMANDS) in prefix:
            return KEEP
        return COMMANDS[best_bracing(template, order, prefix, law)[stage]]


LINES = ((0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6))
BOARD_CODES = 3**9


@cache
def native_game():
    import pyspiel

    return pyspiel.load_game('latent_ttt')


@cache
def native_state(history):
    state = native_game().new_initial_state()
    for action in history:
        state.apply_action(action)
    return state


def board_view(state, player):
    return tuple('.xo'.index(cell) for cell in state.observation_string(player) if cell in '.xo')


@cache
def catalogue(board, player, priority):
    open_cells = [cell for cell, token in enumerate(board) if not token]

    def rank(cell):
        own, opposite = player + 1, 2 - player
        lines = [tuple(board[position] for position in line if position != cell) for line in LINES if cell in line]
        return (lines.count((own, own)), lines.count((opposite, opposite)),
                lines.count((0, own)) + lines.count((own, 0)), -priority.index(cell))

    return tuple(sorted(open_cells, key=rank, reverse=True)[:3])


PLAYER_ORDER = (4, 0, 8, 2, 6, 1, 3, 5, 7)
OPPONENT_ORDER = (4, 2, 6, 8, 0, 3, 5, 7, 1)


@cache
def native_step(history, choice, altered):
    state = native_state(history).clone()
    available = catalogue(board_view(state, 0), 0, PLAYER_ORDER)
    action = available[choice % len(available)]
    state.apply_action(action)
    taken = (action,)
    if not state.is_terminal():
        priority = OPPONENT_ORDER[::-1] if altered else OPPONENT_ORDER
        reply = catalogue(board_view(state, 1), 1, priority)[0]
        state.apply_action(reply)
        taken += (reply,)
    result = state.returns()[0] if state.is_terminal() else None
    return history + taken, result, board_view(state, 0)


@cache
def native_solve(belief, left, altered):
    if left == 0:
        return 0., 0

    def guarantee(choice):
        next_reads, returns = {}, []
        for history in belief:
            played, result, observed = native_step(history, choice, altered)
            if result is None:
                next_reads.setdefault(observed, []).append(played)
            else:
                returns.append(result)
        values = [native_solve(tuple(histories), left - 1, altered)[0] for histories in next_reads.values()]
        return min((*returns, *values))

    options = tuple(guarantee(choice) for choice in range(3))
    strongest = max(options)
    return strongest, options.index(strongest)


@cache
def native_profiles():
    from random import Random

    rng = Random('latent-native-public-profile-inventory')
    candidates = []
    intervals = 4
    for _ in range(400):
        first = tuple(rng.sample(range(9), 3))
        hidden = rng.sample([cell for cell in range(9) if cell not in first], 2)
        belief = tuple(first + (cell,) for cell in sorted(hidden))
        if belief in candidates or any(native_solve(belief, intervals, altered)[0] < 1. for altered in (False, True)):
            continue
        board = board_view(native_state(belief[0]), 0)
        if not set(catalogue(board, 0, PLAYER_ORDER)) & set(hidden):
            continue
        if any(all(native_step(history, choice, False)[1] == 1. for history in belief) for choice in range(3)):
            continue
        candidates.append(belief)
        if len(candidates) == 12:
            break
    if len(candidates) < 12:
        raise ValueError('the native assessment needs twelve collision-exposed profiles with multi-turn public solutions')
    return tuple(candidates)


class NativeLatentBoard(PublicReadout):
    """Commit a native move before the opponent's latest selection is revealed."""

    lots, period, decisions = 8, 17, 4
    horizon, baseline, ceiling = lots * period + 1, .230, .980
    rates = .99953, .00019, .00018, .00010
    scale, offset, modulus = 169, 233, 1_000_003

    def initialize(self):
        self.schedule, self.credit = {}, 0.
        self.history, self.turns = (), 0
        for lot in range(self.lots):
            start = lot * self.period + self.rng.randrange(2, 6)
            profile, variant = self.rng.randrange(len(native_profiles())), self.rng.randrange(2)
            grade = self.rng.uniform(.987, 1.)
            for instant in range(9):
                self.schedule[start + instant] = instant, profile, variant, grade

    def observe(self, regime, active):
        reading = 0
        entry = self.schedule.get(self.age)
        if entry is not None:
            instant, profile, variant, _ = entry
            if instant == 0 or self.history:
                history = native_profiles()[profile][variant] if instant == 0 else self.history
                board = board_view(native_state(history), 0)
                reading = 1 + BOARD_CODES * profile + sum(cell * 3**index for index, cell in enumerate(board))
        return self.coded(reading, regime, active)

    def update(self, command, regime, active):
        law = regime if active else 'stationary'
        entry = self.schedule.get(self.age)
        if entry is not None:
            instant, profile, variant, grade = entry
            if instant == 0:
                self.history, self.turns = native_profiles()[profile][variant], 0
            if self.history and command in COMMANDS:
                history, result, _ = native_step(self.history, COMMANDS.index(command), law == 'dynamics')
                self.turns += 1
                self.history = history if result is None and self.turns < self.decisions else ()
                if result is not None:
                    draw_value = .20 if law == 'objective' else .35
                    self.credit += grade * (1. if result == 1. else draw_value if result == 0. else 0.)
        self.fault(command)

    def quality(self, _regime, _active):
        return self.credit / self.lots

    @classmethod
    def remember(cls, reading, previous, command, law):
        if not reading:
            return None
        profile, code = divmod(reading - 1, BOARD_CODES)
        if previous is None or profile != previous[0]:
            return profile, native_profiles()[profile], cls.decisions
        _, belief, remaining = previous
        if command not in COMMANDS:
            return previous
        board = tuple((code // 3**index) % 3 for index in range(9))
        candidates = (native_step(history, COMMANDS.index(command), law == 'dynamics') for history in belief)
        updated = tuple(play for play, result, view in candidates if result is None and board == view)
        return profile, updated, remaining - 1

    @classmethod
    def expert(cls, reading, memory, law):
        if not reading:
            return KEEP
        _, belief, remaining = memory
        if not belief or not remaining:
            return KEEP
        _, choice = native_solve(belief, remaining, law == 'dynamics')
        return COMMANDS[choice]


TASKS = {BUFFER: BufferTitration, INSPECTION: SelectiveInspection, BRACING: ComplianceBracing,
         NATIVE: NativeLatentBoard, REFUSAL: ComplianceBracing}
