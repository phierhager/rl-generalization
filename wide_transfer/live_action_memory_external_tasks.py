"""Later-selected continuous trapping, native Tarok, selective engraving and ternary memory."""

from functools import cache
from itertools import product
from math import exp, isclose, tanh
from random import Random
from statistics import mean

from wide_transfer.lease_retention_tasks import PressureProcess
from wide_transfer.panel import REGIMES
from wide_transfer.public_cue_transfer_external_tasks import DelayedChallenge
from wide_transfer.scope_monitor_tasks import FAST, KEEP, REVERSE, SECURE


TRAP = 'stochastic_delayed_optical_trap_guidance'
TAROK = 'native_tarok_talon_and_discard'
ENGRAVE = 'irreversible_coupled_depth_engraving'
REGISTER = 'stochastic_censored_ternary_register_tracking'
REFUSAL = 'ternary_register_without_attested_retreat'
NOMINATIONS = {TRAP: 'dynamics', TAROK: 'actions', ENGRAVE: 'objective', REGISTER: 'observation'}
COMMANDS = SECURE, FAST, REVERSE


def clipped(value, low, high):
    return max(low, min(high, value))


class OpticalTrap(DelayedChallenge):
    """Control a two-dimensional trapped particle with delayed forcing and correlated drift."""

    horizon, baseline, ceiling = 109, .224, .974
    rates, scale, offset, modulus = (.99950, .00021, .00018, .00011), 71, 337, 1_000_003
    forces = ((.30, 0.), (-.15, .26), (-.15, -.26), (0., 0.))
    targets = ((.42, .24), (-.38, .36), (-.31, -.42), (.35, -.38))
    resolution = 9

    def initialize(self):
        self.x, self.y = self.rng.uniform(-.4,.4), self.rng.uniform(-.4,.4)
        self.vx = self.vy = self.wind_x = self.wind_y = 0.
        self.queued, self.total = 3, 0.
        self.loads = []
        target = self.rng.randrange(len(self.targets))
        for _ in range(self.horizon):
            if self.rng.random() < .19:
                target = self.rng.randrange(len(self.targets))
            self.loads.append((target, self.rng.uniform(-.065,.065), self.rng.uniform(-.065,.065),
                               self.rng.uniform(.982,1.)))

    def reading(self):
        target, _, _, _ = self.loads[self.age]
        reading = 4*target + self.queued
        for value in (self.x, self.y, self.vx, self.vy):
            reading = self.resolution*reading + clipped(round(4*value)+4, 0, self.resolution-1)
        return reading

    def observe(self, regime, active):
        return self.coded(self.reading(), regime, active)

    @classmethod
    def defects(cls, reading, law):
        terms = []
        for _ in range(4):
            reading, digit = divmod(reading, cls.resolution)
            terms.append((digit-4)/4)
        x, y, vx, vy = reversed(terms)
        target, stored = divmod(reading, 4)
        tx, ty = cls.targets[(target+2)%4 if law=='objective' else target]
        fx, fy = cls.forces[stored]
        shear, carry = (.49,.33) if law=='dynamics' else (.27,.20)
        u = .55*x + .37*vx + shear*y + carry*fx
        v = .55*y + .37*vy - shear*x + carry*fy
        return tuple((tx-u-force_x)**2 + (ty-v-force_y)**2 for force_x,force_y in cls.forces[:3])

    def update(self, command, regime, active):
        law = regime if active else 'stationary'
        _, gust_x, gust_y, grade = self.loads[self.age]
        fx, fy = self.forces[self.queued]
        if command in COMMANDS:
            defects = self.defects(self.reading(), law)
            self.total += grade*exp(-4.5*(defects[COMMANDS.index(command)]-min(defects)))
        self.wind_x = .83*self.wind_x + gust_x
        self.wind_y = .83*self.wind_y + gust_y
        rotation, elasticity = (.16,.22) if law=='dynamics' else (.08,.31)
        vx = .64*self.vx - elasticity*(self.x**3-self.x) + rotation*self.y + fx + self.wind_x
        vy = .64*self.vy - elasticity*(self.y**3-self.y) - rotation*self.x + fy + self.wind_y
        self.vx, self.vy = tanh(vx), tanh(vy)
        self.x, self.y = tanh(.82*self.x+.31*self.vx), tanh(.82*self.y+.31*self.vy)
        self.queued = COMMANDS.index(command) if command in COMMANDS else 3
        self.fault(command)

    def quality(self, _regime, _active):
        return self.total/(self.horizon-1)

    @classmethod
    def expert(cls, reading, _state, law):
        deficits = cls.defects(reading, law)
        return COMMANDS[min(range(3),key=deficits.__getitem__)]


@cache
def talon(seed):
    import pyspiel

    game = pyspiel.load_game(f'tarok(players=3,rng_seed={seed})')
    state = game.new_initial_state()
    state.apply_action(0)
    bidder = state.current_player()
    state.apply_action(3)
    for _ in range(8):
        if state.action_to_string(state.legal_actions()[0]).startswith('Talon set'):
            return state, bidder, state.information_state_string(bidder)
        state.apply_action(3 if state.current_player()==bidder else 0)
    raise ValueError('the native simple contract must reach a talon exchange')


@cache
def tarok_plans(seed, style, law):
    start, bidder, _ = talon(seed)
    outcomes = []
    for taken, discard in product(range(3),repeat=2):
        state = start.clone()
        state.apply_action(taken)
        legal = state.legal_actions()
        state.apply_action(legal[discard*(len(legal)-1)//2])
        for step in range(80):
            if state.is_terminal():
                break
            legal = state.legal_actions()
            opponent = state.current_player()!=bidder
            strong = bool(style) ^ (law == 'dynamics')
            high_card = strong if opponent else step % 2 == 1
            state.apply_action(legal[-1] if high_card else legal[0])
        if not state.is_terminal():
            raise ValueError('a native contract continuation must return terminal scores')
        result = state.returns()[bidder]
        outcomes.append(-abs(result+38.) if law=='objective' else result)
    low, high = min(outcomes), max(outcomes)
    return tuple((value-low)/(high-low) if high>low else 1. for value in outcomes)


@cache
def public_deals():
    selected, observed = [], set()
    for seed in range(20, 120):
        reading = talon(seed)[2]
        if reading in observed:
            continue
        options = [tarok_plans(seed,style,law) for style,law in product(range(2),('stationary','dynamics','objective'))]
        if all(min(row)<.30 and max(row)>=1. for row in options):
            selected.append(seed)
            observed.add(reading)
        if len(selected)==14:
            return tuple(selected)
    raise ValueError('require diverse publicly distinguishable native deals with a useful bidding contrast')


class NativeTarok(DelayedChallenge):
    """Choose a talon and a discard before native trick play determines the contract payout."""

    games, horizon, baseline, ceiling = 7, 113, .231, .981
    rates, scale, offset, modulus = (.99951, .00021, .00017, .00011), 43, 977, 65537

    def initialize(self):
        self.schedule, self.drawn, self.total = {}, {}, 0.
        cursor = 2
        for game in range(self.games):
            seed = self.rng.randrange(len(public_deals()))
            style = self.rng.getrandbits(1)
            grade = self.rng.uniform(.979,1.)
            cursor += self.rng.randrange(1,4)
            self.schedule[cursor] = game, seed, style, grade, False
            cursor += self.rng.randrange(3,7)
            self.schedule[cursor] = game, seed, style, grade, True
            cursor += self.rng.randrange(2,5)

    def observe(self, regime, active):
        word = 0
        if self.age in self.schedule:
            game, seed, style, _, discard = self.schedule[self.age]
            word = 1 + 2*seed + style
            if discard:
                word = 301 + 4*(word-1) + self.drawn.get(game,3)
        return self.coded(word, regime, active)

    def update(self, command, regime, active):
        entry = self.schedule.get(self.age)
        if entry is not None and command in COMMANDS:
            game, seed, style, grade, discard = entry
            choice = COMMANDS.index(command)
            if not discard:
                self.drawn[game] = choice
            elif game in self.drawn:
                law = regime if active else 'stationary'
                scores = tarok_plans(public_deals()[seed],style,law)
                self.total += grade*scores[3*self.drawn[game]+choice]
        self.fault(command)

    def quality(self, _regime, _active):
        return self.total/self.games

    @classmethod
    def expert(cls, word, _state, law):
        if not word:
            return KEEP
        selected = word>=301
        if selected:
            position, taken = divmod(word-301,4)
            if taken==3:
                return KEEP
        else:
            position = word-1
        seed, style = divmod(position,2)
        scores = tarok_plans(public_deals()[seed],style,law)
        if selected:
            plan = max(range(3),key=lambda option: scores[3*taken+option])
        else:
            plan = max(range(9),key=scores.__getitem__)//3
        return COMMANDS[plan]


DEPTHS = ((2,1,0),(0,2,1),(1,0,2))
DEEPER = ((3,1,0),(0,3,1),(1,0,3))
CUT_COUNTS = tuple(counts for counts in product(range(5),repeat=3) if sum(counts)<=4)


def engraving(counts, effects):
    return tuple(sum(n*depth for n,depth in zip(counts, row, strict=True)) for row in zip(*effects,strict=True))


@cache
def depth_controls(deeper):
    effects = DEEPER if deeper else DEPTHS
    return {engraving(counts,effects): counts for counts in CUT_COUNTS}


class DepthEngraving(DelayedChallenge):
    """Engrave six surfaces with coupled, irreversible removal at variable decision times."""

    surfaces, horizon, baseline, ceiling = 6, 139, .238, .988
    rates, scale, offset, modulus = (.99949, .00020, .00020, .00011), 89, 239, 1_000_003

    def initialize(self):
        self.schedule, self.depth = {}, (0,0,0)
        self.total, self.completed = 0., 0
        cursor = 1
        for _ in range(self.surfaces):
            strokes = tuple(self.rng.randrange(3) for _ in range(4))
            counts = tuple(strokes.count(index) for index in range(3))
            grade = self.rng.uniform(.982,1.)
            for turn in range(4):
                cursor += self.rng.randrange(1,4)
                self.schedule[cursor] = counts, turn, grade
            cursor += self.rng.randrange(2,6)

    def observe(self, regime, active):
        word = 0
        if self.age in self.schedule:
            counts, turn, _ = self.schedule[self.age]
            scores = (*counts[:2], *((0,0,0) if turn==0 else self.depth))
            word = 1
            for score in scores:
                word = 13*word + score
        return self.coded(word, regime, active)

    @staticmethod
    def target(counts, law):
        return counts[::-1] if law=='objective' else counts

    def update(self, command, regime, active):
        if self.age in self.schedule:
            counts, turn, grade = self.schedule[self.age]
            if turn==0:
                self.depth = (0,0,0)
            law = regime if active else 'stationary'
            effects = DEEPER if law=='dynamics' else DEPTHS
            if command in COMMANDS:
                self.depth = tuple(a+b for a,b in zip(self.depth,effects[COMMANDS.index(command)],strict=True))
            if turn==3 and self.depth==engraving(self.target(counts,law),effects):
                self.completed += 1
                self.total += grade
        self.fault(command)

    def quality(self, _regime, _active):
        return self.total/self.surfaces if self.completed>=self.surfaces-1 else 0.

    @classmethod
    def expert(cls, word, _state, law):
        if not word:
            return KEEP
        digits = []
        for _ in range(5):
            word, digit = divmod(word,13)
            digits.append(digit)
        x, y, a, b, c = reversed(digits)
        needed = cls.target((x,y,4-x-y),law)
        performed = depth_controls(law=='dynamics').get((a,b,c))
        if performed is None:
            return KEEP
        return next((action for index,action in enumerate(COMMANDS) if needed[index]>performed[index]), KEEP)


def next_register(level, command, law):
    if command == SECURE:
        return 0
    if command == FAST:
        return (level + (2 if law=='dynamics' else 1)) % 3
    if command == REVERSE:
        return (1-level)%3
    return level


class TernaryRegister(DelayedChallenge):
    """Translate two noisy reports while physical commands reset or move a latent register."""

    rounds, horizon, baseline, ceiling = 9, 122, .226, .976
    rates, scale, offset, modulus = (.99950, .00021, .00018, .00011), 53, 617, 65537
    opener, commit = 17, 19

    def initialize(self):
        self.words, self.slots, self.commitments = {}, {}, {}
        self.register, self.correct, self.total = 0, 0, 0.
        cursor = 0
        for _ in range(self.rounds):
            cursor += self.rng.randrange(1,4)
            self.words[cursor] = self.opener
            bits = []
            for slot in range(2):
                cursor += self.rng.randrange(1,4)
                value = self.rng.getrandbits(1)
                bits.append(value)
                self.slots[cursor] = slot, value, self.rng.random()
            cursor += self.rng.randrange(1,4)
            self.words[cursor] = self.commit
            self.commitments[cursor] = (bits[0]+2*bits[1])%3, self.rng.uniform(.982,1.)

    def observe(self, regime, active):
        word = self.words.get(self.age,0)
        if self.age in self.slots:
            slot, bit, noise = self.slots[self.age]
            error = noise < (.004 if regime=='dynamics' and active else .0015)
            word = 1+2*slot+(bit^error)
        return self.coded(word, regime, active)

    def update(self, command, regime, active):
        if self.age in self.commitments:
            report, grade = self.commitments[self.age]
            law = regime if active else 'stationary'
            expected = COMMANDS[(report+self.register+(law=='objective'))%3]
            if command == expected:
                self.correct += 1
                self.total += grade
            self.register = next_register(self.register,command,law)
        self.fault(command)

    def quality(self, _regime, _active):
        return self.total/self.rounds if self.correct>=self.rounds-1 else 0.

    @classmethod
    def remember(cls, word, memory, previous, law):
        register, report, last = memory if memory is not None else (0,0,0)
        if last == cls.commit:
            register = next_register(register,previous,law)
        if word == cls.opener:
            report = 0
        if 1 <= word <= 4:
            slot, bit = divmod(word-1,2)
            report += (slot+1)*bit
        return register, report, word

    @classmethod
    def expert(cls, word, memory, law):
        register, report, _ = memory
        return COMMANDS[(report+register+(law=='objective'))%3] if word==cls.commit else KEEP


TASKS = {TRAP: OpticalTrap, TAROK: NativeTarok, ENGRAVE: DepthEngraving,
         REGISTER: TernaryRegister, REFUSAL: TernaryRegister}


def payout(family, law, seed, witness=False):
    chooser, task = Random(seed), TASKS[family](seed,law)
    try:
        word = task.reset(law, True, (0.,0.), (False,False))
        previous, state = KEEP, None
        for age in range(task.horizon-1):
            if witness:
                if law=='observation':
                    word = (word-task.offset)*pow(task.scale,-1,task.modulus)%task.modulus
                if hasattr(task,'remember'):
                    state = task.remember(word,state,previous,law)
                command = KEEP if age<task.horizon//5 else task.expert(word,state,law)
            else:
                command = chooser.choice(task.actions)
            physical = REVERSE if command==SECURE else SECURE if command==REVERSE else command
            word, raw, done = task.step(physical if law=='actions' else command,law,True)
            previous = command
            if done:
                expected = min(task.ceiling,task.baseline+PressureProcess.width*task.quality(law,True))
                if not isclose(raw,expected,abs_tol=1e-12) or not task.baseline <= raw <= task.ceiling:
                    raise ValueError(f'{family} {law} violated the neutral payoff envelope')
                return (raw-task.baseline)/(task.ceiling-task.baseline)
        raise ValueError(f'{family} {law} failed to reach its terminal payoff')
    finally:
        task.close()


def payout_check(_design):
    for family, law in product(NOMINATIONS, REGIMES):
        seed = f'action-memory-transfer-qualification:{family}:{law}'
        values = [payout(family,law,f'{seed}:{draw}') for draw in range(32)]
        yield dict(family=family, law=law, draws=len(values), graded=sum(0.<value<1. for value in values),
                   mean_random_gain=mean(values), min_gain=min(values), max_gain=max(values),
                   delayed_witness_gain=payout(family,law,f'{seed}:delayed-witness',witness=True))
