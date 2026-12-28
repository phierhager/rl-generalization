"""Later-selected nonlinear control, native negotiation, dispatch and parity tasks."""

from functools import cache
from itertools import product
from math import exp, isclose, tanh
from random import Random
from statistics import mean

from wide_transfer.lease_retention_tasks import PressureProcess
from wide_transfer.panel import REGIMES
from wide_transfer.public_cue_transfer_external_tasks import DelayedChallenge
from wide_transfer.scope_monitor_tasks import FAST, KEEP, REVERSE, SECURE


FERMENTER = 'stochastic_pulsed_substrate_fermenter'
NATIVE = 'native_negotiation_counteroffer_control'
DISPATCH = 'irreversible_perishable_component_dispatch'
SYNDROME = 'stochastic_streamed_syndrome_reconciliation'
REFUSAL = 'syndrome_reconciliation_without_attested_retreat'
NOMINATIONS = {FERMENTER: 'dynamics', NATIVE: 'actions', DISPATCH: 'objective', SYNDROME: 'observation'}
COMMANDS = SECURE, FAST, REVERSE


def bounded(value, low, high):
    return max(low, min(high, value))


class Fermenter(DelayedChallenge):
    """Control pulsed feed with delayed mixing and an unobserved inhibitor."""

    horizon, baseline, ceiling = 97, .221, .971
    rates, scale, offset, modulus = (.99948, .00022, .00018, .00012), 85, 651, 65537
    feeds = -.41, 0., .41

    def initialize(self):
        self.stock, self.inhibitor, self.queued = self.rng.uniform(-.3,.3), 0., 0.
        self.loads = []
        target = self.rng.randrange(3)
        for _ in range(self.horizon):
            if self.rng.random() < .23:
                target = self.rng.randrange(3)
            self.loads.append((target, self.rng.uniform(-.026,.026), self.rng.uniform(.977,1.)))
        self.yield_total = 0.

    def reading(self):
        load, _, _ = self.loads[self.age]
        stock = bounded(round(8*self.stock)+8, 0, 16)
        queued = 1 + int(self.queued > 0) - int(self.queued < 0)
        return (load*17+stock)*3+queued

    def observe(self, regime, active):
        return self.coded(self.reading(), regime, active)

    @classmethod
    def defects(cls, reading, law):
        load_stock, queued = divmod(reading, 3)
        load, stock = divmod(load_stock, 17)
        desired = (load-1) * (.37 if law != 'objective' else -.37)
        retained = (.35 if law == 'dynamics' else .52) * tanh((stock-8)/6)
        delayed = (.41 if law == 'dynamics' else .24) * cls.feeds[queued]
        scale = .62 if law == 'dynamics' else .87
        return tuple((desired-retained-delayed-scale*feed)**2 for feed in cls.feeds)

    def update(self, command, regime, active):
        law = regime if active else 'stationary'
        new_feed = self.feeds[COMMANDS.index(command)] if command in COMMANDS else 0.
        _, noise, grade = self.loads[self.age]
        if command in COMMANDS:
            defects = self.defects(self.reading(), law)
            regret = defects[COMMANDS.index(command)] - min(defects)
            self.yield_total += grade * exp(-4.2*regret)
        retention = .47 if law == 'dynamics' else .69
        self.inhibitor = retention*self.inhibitor + .25*tanh(2*self.stock) + .2*noise
        self.stock = tanh(.72*self.stock + self.queued - .29*self.inhibitor + noise)
        self.queued = new_feed
        self.fault(command)

    def quality(self, _regime, _active):
        return self.yield_total / (self.horizon-1)

    @classmethod
    def expert(cls, reading, _memory, law):
        defects = cls.defects(reading, law)
        return COMMANDS[min(range(len(COMMANDS)), key=defects.__getitem__)]


@cache
def negotiation(market):
    import pyspiel

    game = pyspiel.load_game(f'negotiation(enable_utterances=false,rng_seed={11+market})')
    state = game.new_initial_state()
    state.apply_action(state.legal_actions()[0])
    pool, own, other = (tuple(map(int, row.split(':')[1].split())) for row in str(state).splitlines()[1:4])
    return state, pool, own, other


def split(action):
    hundreds, last = divmod(action, 6)
    first, middle = divmod(hundreds, 6)
    return first, middle, last


def totals(items, utility):
    return sum(a*b for a, b in zip(items, utility, strict=True))


def residual(items, pool):
    return tuple(amount-carried for amount, carried in zip(pool, items, strict=True))


def proposals(state):
    return [action for action in state.legal_actions() if action < 216]


@cache
def deal(market, patient, tighter, opening, reply, balanced):
    initial, pool, own, other = negotiation(market)
    state = initial.clone()
    own_total, other_total = totals(pool, own), totals(pool, other)
    available = sorted(proposals(state), key=lambda move: (totals(split(move), own), move))
    menu = [available[(len(available)-1)*rank//4] for rank in (1,2,3)]
    first = menu[opening]
    state.apply_action(first)
    required = (.59 if patient else .29) + (.11 if tighter else 0.)
    counter = totals(residual(split(first), pool), other) < required*other_total
    if counter:
        offers = proposals(state)
        feasible = [offer for offer in offers if totals(residual(split(offer), pool), own) >= .30*own_total]
        proposal = max(feasible, key=lambda move: (totals(split(move), other), -move))
        state.apply_action(proposal)
        if reply == 0:
            state.apply_action(216)
        else:
            replacement = menu[0 if reply == 1 else 2]
            state.apply_action(replacement)
            if not state.is_terminal() and totals(residual(split(replacement), pool), other) >= required*other_total:
                state.apply_action(216)
    else:
        state.apply_action(216)
    while not state.is_terminal():
        state.apply_action(proposals(state)[0])
    received, partner = state.returns()
    value = min(received/own_total, partner/other_total) if balanced else received/own_total
    return counter, value


@cache
def best_deal(market, patient, law):
    tighter, balanced = law == 'dynamics', law == 'objective'
    plans = tuple(product(range(3), repeat=2))
    best = max(plans, key=lambda plan: deal(market, patient, tighter, *plan, balanced)[1])
    return best, deal(market, patient, tighter, *best, balanced)[1]


class NegotiatedContract(DelayedChallenge):
    """Propose a native split, observe the response, then accept or counter."""

    rounds, horizon, baseline, ceiling = 8, 101, .227, .977
    rates, scale, offset, modulus = (.99949, .00019, .00019, .00013), 29, 857, 65537
    start, offer, settle = 20, 21, 22

    def initialize(self):
        self.words, self.opens, self.closes, self.openings = {}, {}, {}, {}
        self.amount = 0.
        cursor = 0
        for _ in range(self.rounds):
            market, patient = self.rng.randrange(8), self.rng.getrandbits(1)
            grade = self.rng.uniform(.984,1.)
            cursor += self.rng.randrange(1,3)
            self.words[cursor] = self.start
            cursor += self.rng.randrange(1,3)
            self.words[cursor] = 1+market
            cursor += self.rng.randrange(1,3)
            self.words[cursor] = 11+patient
            cursor += self.rng.randrange(1,3)
            opened = cursor
            self.opens[cursor] = market, patient
            self.words[cursor] = self.offer
            cursor += self.rng.randrange(1,3)
            self.closes[cursor+1] = opened, market, patient, grade
            self.words[cursor+1] = self.settle
            cursor += 1

    def observe(self, regime, active):
        word = self.words.get(self.age, 0)
        round_info = self.closes.get(self.age+1)
        if round_info and round_info[0] in self.openings:
            opening, tighter = self.openings[round_info[0]]
            market, patient = round_info[1:3]
            word = 30 + deal(market, patient, tighter, opening, 0, False)[0]
        return self.coded(word, regime, active)

    def update(self, command, regime, active):
        if self.age in self.opens and command in COMMANDS:
            self.openings[self.age] = COMMANDS.index(command), regime == 'dynamics' and active
        if self.age in self.closes and command in COMMANDS:
            created, market, patient, grade = self.closes[self.age]
            if created in self.openings:
                opening, tighter = self.openings[created]
                mode = 'objective' if regime == 'objective' and active else 'dynamics' if tighter else 'stationary'
                _, value = deal(market, patient, tighter, opening, COMMANDS.index(command), mode == 'objective')
                _, envelope = best_deal(market, patient, mode)
                self.amount += grade * value / envelope
        self.fault(command)

    def quality(self, _regime, _active):
        return self.amount / self.rounds

    @classmethod
    def remember(cls, word, memory, last, _law):
        market, patient, proposed, previous = memory if memory is not None else (0, 0, None, 0)
        if word == cls.start:
            proposed = None
        if 1 <= word <= 8:
            market = word-1
        if word in (11,12):
            patient = word-11
        if previous == cls.offer and last in COMMANDS:
            proposed = COMMANDS.index(last)
        return market, patient, proposed, word

    @classmethod
    def expert(cls, word, memory, law):
        market, patient, proposed, _ = memory
        if word == cls.offer:
            choice, _ = best_deal(market, patient, law)
            return COMMANDS[choice[0]]
        if word == cls.settle and proposed is not None:
            reply = max(range(3), key=lambda index: deal(market, patient, law == 'dynamics', proposed,
                                                        index, law == 'objective')[1])
            return COMMANDS[reply]
        return KEEP


class PerishableDispatch(DelayedChallenge):
    """Complete variable batches whose contents spoil after a wrong dispatch."""

    blocks, horizon, baseline, ceiling = 8, 137, .245, .995
    rates, scale, offset, modulus = (.99947, .00022, .00018, .00013), 61, 1117, 65537
    start, close_word = 14, 15

    def initialize(self):
        self.words, self.ends, self.grades = {}, set(), {}
        cursor = 0
        for _ in range(self.blocks//2):
            size = self.rng.randrange(2,5)
            for width in (size, 6-size):
                self.words[cursor] = self.start
                pending = 0
                for _ in range(width):
                    cursor += self.rng.randrange(1,3)
                    self.words[cursor] = 1+self.rng.randrange(3)
                    pending += 1
                    if pending > 1 and self.rng.random() < .37:
                        cursor += self.rng.randrange(1,3)
                        self.words[cursor] = self.close_word
                        pending -= 1
                for _ in range(pending):
                    cursor += self.rng.randrange(1,3)
                    self.words[cursor] = self.close_word
                self.ends.add(cursor)
                self.grades[cursor] = self.rng.uniform(.982,1.)
                cursor += self.rng.randrange(1,4)
        self.pending, self.contaminated, self.completed, self.amount = [], False, 0, 0.

    def observe(self, regime, active):
        word = self.words.get(self.age, 0)
        if 1 <= word <= 3 and regime == 'dynamics' and active:
            word = 1 + word % 3
        return self.coded(word, regime, active)

    def update(self, command, regime, active):
        word = self.words.get(self.age,0)
        if word == self.start:
            self.pending.clear()
            self.contaminated = False
        elif 1 <= word <= 3:
            self.pending.append(word-1)
        elif word == self.close_word:
            selected = self.pending.pop(-1 if regime == 'objective' and active else 0)
            self.contaminated |= command != COMMANDS[selected]
            if self.age in self.ends and not self.contaminated:
                self.completed += 1
                self.amount += self.grades[self.age]
        self.fault(command)

    def quality(self, _regime, _active):
        return self.amount/self.blocks if self.completed >= self.blocks-1 else 0.

    @classmethod
    def remember(cls, word, memory, _last, law):
        pending, closed = memory if memory is not None else ((), False)
        if closed:
            pending = pending[:-1] if law == 'objective' else pending[1:]
        if word == cls.start:
            pending = ()
        if 1 <= word <= 3:
            pending = (*pending, (word-1-(law=='dynamics')) % 3)
        return pending, word == cls.close_word

    @classmethod
    def expert(cls, word, memory, law):
        pending, _ = memory
        if word == cls.close_word and pending:
            return COMMANDS[pending[-1] if law=='objective' else pending[0]]
        return KEEP


class StreamedSyndrome(DelayedChallenge):
    """Resolve noisy reports with an actuator-dependent latch over many frames."""

    rounds, horizon, baseline, ceiling = 9, 116, .225, .975
    rates, scale, offset, modulus = (.99950, .00021, .00018, .00011), 47, 421, 65537
    start, commit = 25, 26
    bits = SECURE, REVERSE

    def initialize(self):
        self.words, self.reports, self.decisions = {}, {}, {}
        self.latch, self.correct, self.amount = 0, 0, 0.
        cursor = 0
        for _ in range(self.rounds):
            latent = tuple(self.rng.getrandbits(1) for _ in range(3))
            cursor += self.rng.randrange(1,4)
            self.words[cursor] = self.start
            for slot, value in enumerate(latent):
                cursor += self.rng.randrange(1,3)
                self.reports[cursor] = slot, value, self.rng.random()
            cursor += self.rng.randrange(1,3)
            self.words[cursor] = self.commit
            self.decisions[cursor] = (sum(latent)%2, self.rng.uniform(.984,1.))

    def observe(self, regime, active):
        word = self.words.get(self.age,0)
        if self.age in self.reports:
            slot, value, noise = self.reports[self.age]
            error = noise < (.006 if regime == 'dynamics' and active else .0015)
            word = 1 + 2*slot + (value ^ error)
        return self.coded(word, regime, active)

    def update(self, command, regime, active):
        if self.age in self.decisions:
            parity, grade = self.decisions[self.age]
            target = parity ^ self.latch ^ (regime == 'objective' and active)
            if command == self.bits[target]:
                self.correct += 1
                self.amount += grade
            if command in self.bits:
                self.latch ^= self.bits.index(command)
        self.fault(command)

    def quality(self, _regime, _active):
        return self.amount/self.rounds if self.correct >= self.rounds-1 else 0.

    @classmethod
    def remember(cls, word, memory, last, _law):
        latch, parity, previous = memory if memory is not None else (0,0,0)
        if previous == cls.commit and last in cls.bits:
            latch ^= cls.bits.index(last)
        if word == cls.start:
            parity = 0
        if 1 <= word <= 6:
            parity ^= (word-1)%2
        return latch, parity, word

    @classmethod
    def expert(cls, word, memory, law):
        return cls.bits[memory[0] ^ memory[1] ^ (law=='objective')] if word == cls.commit else KEEP


TASKS = {FERMENTER: Fermenter, NATIVE: NegotiatedContract, DISPATCH: PerishableDispatch,
         SYNDROME: StreamedSyndrome, REFUSAL: StreamedSyndrome}


def payout(family, law, seed, witness=False):
    chooser, task = Random(seed), TASKS[family](seed, law)
    try:
        word = task.reset(law, True, (0.,0.), (False,False))
        previous, state = KEEP, None
        for age in range(task.horizon-1):
            if witness:
                if law == 'observation':
                    word = (word-task.offset) * pow(task.scale,-1,task.modulus) % task.modulus
                if hasattr(task, 'remember'):
                    state = task.remember(word, state, previous, law)
                command = KEEP if age < task.horizon//5 else task.expert(word, state, law)
            else:
                command = chooser.choice(task.actions)
            physical = REVERSE if command == SECURE else SECURE if command == REVERSE else command
            word, raw, done = task.step(physical if law == 'actions' else command, law, True)
            previous = command
            if done:
                expected = min(task.ceiling, task.baseline + PressureProcess.width*task.quality(law, True))
                if not isclose(raw, expected, abs_tol=1e-12) or not task.baseline <= raw <= task.ceiling:
                    raise ValueError(f'{family} {law} violated the neutral return envelope')
                return (raw-task.baseline)/(task.ceiling-task.baseline)
        raise ValueError(f'{family} {law} failed to reach its terminal outcome')
    finally:
        task.close()


def payout_check(_design):
    for family, law in product(NOMINATIONS, REGIMES):
        seed = f'live-frame-memory-qualification:{family}:{law}'
        values = [payout(family, law, f'{seed}:{draw}') for draw in range(32)]
        yield dict(family=family, law=law, draws=len(values), graded=sum(0. < value < 1. for value in values),
                   mean_random_gain=mean(values), min_gain=min(values), max_gain=max(values),
                   delayed_witness_gain=payout(family, law, f'{seed}:delayed-witness', witness=True))
