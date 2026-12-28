"""Later-selected mechanisms for public readback and complete-program learning."""

from functools import cache
from itertools import permutations, product
from math import exp

from wide_transfer.live_checked_representation_external_dynamics import PublicReadout, clip, quantize
from wide_transfer.scope_monitor_tasks import FAST, KEEP, REVERSE, SECURE


THERMAL = 'thermoelectric_current_reversal'
OFFERS = 'stochastic_censored_recall_option'
ORIENTATION = 'irreversible_directed_edge_orientation'
NATIVE = 'native_shapley_adaptive_opponent'
REFUSAL = 'directed_orientation_without_attested_retreat'
NOMINATIONS = {THERMAL: 'dynamics', OFFERS: 'observation', ORIENTATION: 'objective', NATIVE: 'actions'}
DRIVES = SECURE, REVERSE, FAST


class ThermoelectricReversal(PublicReadout):
    """Track a load with lagged reversible pumping, backflow and quadratic current heating."""

    horizon, baseline, ceiling = 139, .225, .975
    rates = .99951, .00020, .00019, .00010
    scale, offset, modulus = 71, 887, 1_000_003
    levels, targets, loads = (-.83, .21, .79), (.22, .39, .56), (.045, .091, .137)
    bins = 25

    def initialize(self):
        self.cold, self.hot, self.current = .44, .51, 0.
        self.credit, self.conditions = 0., []
        target, load = self.rng.randrange(3), self.rng.randrange(3)
        for _ in range(self.horizon):
            if self.rng.random() < .12:
                target = self.rng.randrange(3)
            if self.rng.random() < .09:
                load = self.rng.randrange(3)
            self.conditions.append((target, load, self.rng.uniform(-.007, .007), self.rng.uniform(.985, 1.)))

    @classmethod
    def response(cls, cold, hot, current, load, drive, law):
        applied = .63 * current + .37 * drive
        coupling = .22 if law == 'dynamics' else .34
        transfer = coupling * applied * (.48 + .58 * cold)
        leakage = .17 * (hot - cold)
        heating = .076 * applied * applied
        return (clip(.83 * cold + .09 + cls.loads[load] + leakage - transfer + .42 * heating),
                clip(.74 * hot + .093 - .48 * leakage + .57 * transfer + heating), applied)

    @classmethod
    def defects(cls, cold, hot, current, load, target, law):
        goal = cls.targets[(target + (law == 'objective')) % 3]
        result = [cls.response(cold, hot, current, load, drive, law) for drive in cls.levels]
        return tuple((c - goal)**2 + .25 * max(0., h - .65)**2 + .025 * i**2 for c, h, i in result)

    def observe(self, regime, active):
        goal, load, _, _ = self.conditions[self.age]
        raw = goal * 3 + load
        for value, low, high in ((self.cold, 0., 1.), (self.hot, 0., 1.), (self.current, -1., 1.)):
            raw = raw * self.bins + quantize(value, self.bins, low, high)
        return self.coded(raw, regime, active)

    def update(self, command, regime, active):
        law = regime if active else 'stationary'
        goal, load, jitter, grade = self.conditions[self.age]
        drive = 0.
        if command in DRIVES:
            action = DRIVES.index(command)
            losses = self.defects(self.cold, self.hot, self.current, load, goal, law)
            self.credit += grade * exp(-6. * (losses[action] - min(losses)))
            drive = self.levels[action]
        cold, hot, self.current = self.response(self.cold, self.hot, self.current, load, drive, law)
        self.cold, self.hot = clip(cold + jitter), clip(hot - .4 * jitter)
        self.fault(command)

    def quality(self, _regime, _active):
        return self.credit / (self.horizon - 1)

    @classmethod
    def expert(cls, reading, _memory, law):
        reading, current = divmod(reading, cls.bins)
        reading, hot = divmod(reading, cls.bins)
        reading, cold = divmod(reading, cls.bins)
        target, load = divmod(reading, 3)
        scale = cls.bins - 1
        scores = cls.defects(cold / scale, hot / scale, 2. * current / scale - 1., load, target, law)
        return DRIVES[min(range(3), key=scores.__getitem__)]


class CensoredRecallOption(PublicReadout):
    """Keep one expiring offer in reserve while later recalls can be censored."""

    lots, period = 8, 17
    horizon, baseline, ceiling = lots * period + 1, .232, .982
    rates = .99954, .00018, .00018, .00010
    scale, offset, modulus = 47, 83, 257

    def initialize(self):
        self.schedule, self.kept, self.credit = {}, {}, 0.
        for lot in range(self.lots):
            mode = self.rng.randrange(3)
            offers = tuple(0 if self.rng.random() < .13 else self.rng.randrange(1, 8) for _ in range(3))
            times = sorted(self.rng.sample(range(2, self.period - 1), 4))
            grade = self.rng.uniform(.984, 1.)
            for stage, time in enumerate(times):
                self.schedule[lot * self.period + time] = lot, stage, mode, offers, grade

    @staticmethod
    def value(quote, mode, law):
        if not quote:
            return 0.
        preference = (mode + (law == 'objective')) % 3
        ranked = (quote - 1 + 2 * preference) % 7
        return .15 + .115 * ranked

    def observe(self, regime, active):
        entry = self.schedule.get(self.age)
        if entry is None:
            raw = 0
        else:
            lot, stage, mode, offers, _ = entry
            raw = 1 + mode if stage == 0 else (4 + 8 * (stage - 1) + offers[stage - 1])
        return self.coded(raw, regime, active)

    def update(self, command, regime, active):
        law = regime if active else 'stationary'
        entry = self.schedule.get(self.age)
        if entry is not None:
            lot, stage, mode, offers, grade = entry
            if 1 <= stage <= 2 and command == SECURE and offers[stage - 1]:
                self.kept[lot] = offers[stage - 1]
            if stage == 3:
                values = tuple(self.value(quote, mode, law) for quote in offers)
                retention = .74 if law == 'dynamics' else 1.
                ideal = max(values[-1], retention * max(values[:2]))
                if ideal > 0. and command in (FAST, REVERSE):
                    selected = values[-1] if command == FAST else retention * self.value(self.kept.get(lot, 0), mode, law)
                    self.credit += grade * selected / ideal
        self.fault(command)

    def quality(self, _regime, _active):
        return self.credit / self.lots

    @classmethod
    def remember(cls, reading, state, command, _law):
        mode, previous, kept = state if state is not None else (0, 0, 0)
        if command == SECURE and 4 <= previous < 20 and (previous - 4) % 8:
            kept = (previous - 4) % 8
        if 1 <= reading <= 3:
            return reading - 1, reading, 0
        return mode, reading, kept

    @classmethod
    def expert(cls, reading, memory, law):
        if reading < 4:
            return KEEP
        mode, _, kept = memory
        stage, quote = divmod(reading - 4, 8)
        if stage == 2:
            retention = .74 if law == 'dynamics' else 1.
            return FAST if cls.value(quote, mode, law) >= retention * cls.value(kept, mode, law) else REVERSE
        better = cls.value(quote, mode, law) >= cls.value(kept, mode, law)
        return SECURE if quote and better else KEEP


EDGES = ((0, 1), (0, 2), (1, 2), (1, 3), (2, 3))
ORDERS = tuple(permutations(range(len(EDGES))))
ORIENTATIONS = tuple(product(range(3), repeat=len(EDGES)))


@cache
def orientation_merit(template, orientation, law):
    source = 0 if law == 'objective' else 3
    weights = tuple(.55 + .10 * ((3 * template + 2 * edge) % 7) for edge in range(len(EDGES)))
    if law == 'dynamics':
        weights = (.38 * weights[0], *weights[1:])
    directed = tuple((a, b, weight) if move == 0 else (b, a, weight) for (a, b), weight, move in
                     zip(EDGES, weights, orientation, strict=True) if move < 2)
    cuts = ({source}, {source, 1}, {source, 2}, {source, 1, 2})
    capacity = min(sum(weight for a, b, weight in directed if a in cut and b not in cut) for cut in cuts)
    return .06 + capacity - .011 * len(directed)


@cache
def best_orientation(template, order, prefix, law):
    def view(candidate):
        raw = tuple(candidate[ORDERS[order].index(edge)] for edge in range(len(EDGES)))
        return orientation_merit(template, raw, law)

    plans = (plan for plan in ORIENTATIONS if plan[:len(prefix)] == prefix)
    return max(plans, key=view)


class DirectedOrientation(PublicReadout):
    """Commit edge directions irreversibly and score a terminal directed cut."""

    lots, period = 7, 21
    horizon, baseline, ceiling = lots * period + 1, .237, .987
    rates = .99952, .00019, .00018, .00011
    scale, offset, modulus = 79, 227, 4_000_037
    prefix_range = 4**len(EDGES)

    def initialize(self):
        self.schedule, self.orientations, self.credit = {}, {}, 0.
        for lot in range(self.lots):
            template, order, grade = self.rng.randrange(4), self.rng.randrange(len(ORDERS)), self.rng.uniform(.985, 1.)
            times = sorted(self.rng.sample(range(2, self.period - 1), len(EDGES)))
            for stage, time in enumerate(times):
                self.schedule[lot * self.period + time] = lot, template, order, stage, grade

    def observe(self, regime, active):
        entry = self.schedule.get(self.age)
        if entry is None:
            raw = 0
        else:
            lot, template, order, stage, _ = entry
            known = sum((choice + 1) * 4**index for index, choice in enumerate(self.orientations.get(lot, ())))
            raw = 1 + self.prefix_range * (5 * (len(ORDERS) * template + order) + stage) + known
        return self.coded(raw, regime, active)

    def update(self, command, regime, active):
        law = regime if active else 'stationary'
        entry = self.schedule.get(self.age)
        if entry is not None:
            lot, template, order, stage, grade = entry
            plan = self.orientations.setdefault(lot, [])
            if command in DRIVES and len(plan) == stage:
                plan.append(DRIVES.index(command))
            if len(plan) == len(EDGES):
                inverse = tuple(ORDERS[order].index(edge) for edge in range(len(EDGES)))
                optimal = best_orientation(template, order, (), law)
                numerator = orientation_merit(template, tuple(plan[slot] for slot in inverse), law)
                denominator = orientation_merit(template, tuple(optimal[slot] for slot in inverse), law)
                self.credit += grade * numerator / denominator
        self.fault(command)

    def quality(self, _regime, _active):
        return self.credit / self.lots

    @classmethod
    def expert(cls, reading, _state, law):
        if reading == 0:
            return KEEP
        descriptor, code = divmod(reading - 1, cls.prefix_range)
        profile, stage = divmod(descriptor, len(EDGES))
        template, order = divmod(profile, len(ORDERS))
        prefix = tuple((code // 4**slot) % 4 - 1 for slot in range(stage))
        if any(choice < 0 for choice in prefix):
            return KEEP
        return DRIVES[best_orientation(template, order, prefix, law)[stage]]


@cache
def shapley_returns():
    import pyspiel

    game = pyspiel.load_game('matrix_shapleys_game')
    values = {}
    for first, other in product(range(3), repeat=2):
        state = game.new_initial_state()
        if first not in state.legal_actions(0) or other not in state.legal_actions(1):
            raise ValueError('each Shapley command must be a native legal action')
        state.apply_actions([first, other])
        if not state.is_terminal():
            raise ValueError('the native Shapley stage must settle for both players')
        values[first, other] = tuple(state.returns())
    return values


@cache
def shapley_prefix(profile, commands, law):
    seed, style = divmod(profile, 2)
    previous = ()
    payout = 0.
    for stage, decision in enumerate(commands):
        lag = 2 if law == 'dynamics' else 1
        reply = (seed + stage * style) % 3 if len(previous) < lag else (previous[-lag] + 1 + style) % 3
        ours, other = shapley_returns()[decision, reply]
        reward = .05 + .85 * ours + .23 * other
        if law == 'objective':
            reward = .05 + .23 * ours + .85 * other
        payout += (1. + .8 * stage) * reward
        previous += (decision,)
    return payout


@cache
def good_shapley(profile, prefix, law):
    return max((prefix + rest for rest in product(range(3), repeat=3 - len(prefix))),
               key=lambda plan: shapley_prefix(profile, plan, law))


class NativeShapleyResponse(PublicReadout):
    """Choose consecutive native general-sum actions against an adaptive reply."""

    lots, period = 7, 19
    horizon, baseline, ceiling = lots * period + 1, .223, .973
    rates = .99953, .00018, .00018, .00011
    scale, offset, modulus = 43, 93, 4099

    def initialize(self):
        self.schedule, self.commands, self.credit = {}, {}, 0.
        for lot in range(self.lots):
            profile, grade = self.rng.randrange(6), self.rng.uniform(.985, 1.)
            times = sorted(self.rng.sample(range(2, self.period - 1), 3))
            for stage, time in enumerate(times):
                self.schedule[lot * self.period + time] = lot, profile, stage, grade

    def observe(self, regime, active):
        entry = self.schedule.get(self.age)
        raw = 0
        if entry is not None:
            lot, profile, stage, _ = entry
            heard = sum((action + 1) * 4**index for index, action in enumerate(self.commands.get(lot, ())))
            raw = 1 + 16 * (3 * profile + stage) + heard
        return self.coded(raw, regime, active)

    def update(self, command, regime, active):
        law = regime if active else 'stationary'
        entry = self.schedule.get(self.age)
        if entry is not None:
            lot, profile, stage, grade = entry
            played = self.commands.setdefault(lot, [])
            if command in DRIVES and len(played) == stage:
                played.append(DRIVES.index(command))
            if len(played) == 3:
                optimal = shapley_prefix(profile, good_shapley(profile, (), law), law)
                self.credit += grade * shapley_prefix(profile, tuple(played), law) / optimal
        self.fault(command)

    def quality(self, _regime, _active):
        return self.credit / self.lots

    @classmethod
    def expert(cls, reading, _state, law):
        if reading == 0:
            return KEEP
        location, code = divmod(reading - 1, 16)
        profile, stage = divmod(location, 3)
        prefix = tuple((code // 4**slot) % 4 - 1 for slot in range(stage))
        if any(choice < 0 for choice in prefix):
            return KEEP
        return DRIVES[good_shapley(profile, prefix, law)[stage]]


TASKS = {THERMAL: ThermoelectricReversal, OFFERS: CensoredRecallOption, ORIENTATION: DirectedOrientation,
         NATIVE: NativeShapleyResponse, REFUSAL: DirectedOrientation}
