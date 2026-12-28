"""Negotiate in native OpenSpiel under privately valued allocations."""

from collections import defaultdict
from functools import cache
from itertools import product
from random import Random
from statistics import mean

from wide_transfer.envelope_panel import OUTSIDE
from wide_transfer.typed_portfolio import NumericalTokens


ROUNDS = 16
HORIZON = ROUNDS + 1
SHARES = (*product((0., 1.), repeat=3), (.5, .5, .5), (1., .5, .5), (.5, 1., .5), (.5, .5, 1.),
          (0., .5, .5), (.5, 0., .5), (.5, .5, 0.))
ACCEPT = len(SHARES)


def utility(values, allocation):
    return sum(value * count for value, count in zip(values, allocation, strict=True))


def leftover(pool, proposal):
    return tuple(have - keep for have, keep in zip(pool, proposal, strict=True))


@cache
def offers(pool):
    return tuple(tuple(int(count * portion + .5) for count, portion in zip(pool, share, strict=True)) for share in SHARES)


@cache
def setup():
    import pyspiel

    game = pyspiel.load_game("bargaining", {"max_turns": 2 * ROUNDS, "prob_end": .045})
    instances, weights = zip(*game.new_initial_state().chance_outcomes(), strict=True)
    if max(weights) - min(weights) > 1e-12:
        raise ValueError("native bargaining changed its initial instance distribution")
    types = defaultdict(list)
    for instance in game.all_instances():
        types[tuple(instance.pool)].append(tuple(tuple(player) for player in instance.values))
    ids = {tuple(offer.quantities): action for action, offer in enumerate(game.all_offers())}
    return game, dict(types), ids, instances


def reservation(round_number, law):
    tough = law == "dynamics"
    return max(3, (8 if tough else 7) - round_number // (4 if tough else 3))


def acceptance(law):
    return .67 if law == "dynamics" else .93


def objective(first, second, law):
    return (.5 * first + .5 * min(first, second) if law == "objective" else first) / 10.


@cache
def counteroffer(pool, values, minimum):
    menu = offers(pool)
    legal = [split for split in menu if utility(values, split) >= minimum]
    return max(legal, key=lambda split: (sum(leftover(pool, split)), utility(values, split), split))


class Bargaining:
    actions = tuple(range(ACCEPT + 1))

    def __init__(self, rng, spec):
        self.rng, self.floor = rng, spec.baseline
        self.game, _, self.ids, self.instances = setup()
        self.encoder = NumericalTokens((0, 0, 0, -1, -1, -1, 0, 0, 0, 0, 0),
                                       (7, 7, 7, 10, 10, 10, 7, 7, 7, 1, ROUNDS))

    def observe(self, law):
        masked = law == "observation"
        visible = (self.values[0][0], -1, -1) if masked else self.values[0]
        self.public = self.pool, visible, self.pending, self.round
        return self.encoder.read((*self.pool, *visible, *(self.pending or (0, 0, 0)),
                                  int(self.pending is not None), self.round), revision=masked)

    def chance(self):
        while self.state.is_chance_node():
            choices, probabilities = zip(*self.state.chance_outcomes(), strict=True)
            self.state.apply_action(self.stream.choices(choices, probabilities, k=1)[0])

    def reset(self, regime, active):
        self.stream = Random(self.rng.getrandbits(64))
        self.state = self.game.new_initial_state()
        self.state.apply_action(self.stream.choice(self.instances))
        instance = self.state.instance()
        self.pool, self.values = tuple(instance.pool), tuple(tuple(player) for player in instance.values)
        self.round, self.pending = 0, None
        self.encoder.reset()
        return self.observe(regime if active else "stationary")

    def step(self, command, regime, active):
        law = regime if active else "stationary"
        if law == "actions":
            command = (command + 5) % len(self.actions)
        menu = offers(self.pool)
        proposal = menu[command if command != ACCEPT else 8]
        act = self.state.agree_action() if command == ACCEPT and self.pending is not None else self.ids[proposal]
        self.state.apply_action_with_legality_check(act)
        self.round += 1
        self.chance()
        if not self.state.is_terminal():
            minimum = reservation(self.round, law)
            partner = self.values[1]
            gets = utility(partner, leftover(self.pool, proposal))
            if gets >= minimum and self.stream.random() < acceptance(law):
                self.state.apply_action_with_legality_check(self.state.agree_action())
            else:
                self.pending = counteroffer(self.pool, partner, minimum)
                self.state.apply_action_with_legality_check(self.ids[self.pending])
                self.chance()
        finished = self.state.is_terminal() or self.round == ROUNDS
        reward = 0.
        if finished:
            gain = objective(*self.state.returns(), law) if self.state.is_terminal() else 0.
            floor = 0. if regime in OUTSIDE else self.floor
            reward = floor + (1. - floor) * gain
        return self.observe(law), reward, finished

    def close(self):
        pass


@cache
def public_types(pool, visible, pending, round_number, law):
    known = [values for values in setup()[1][pool] if all(expected < 0 or expected == actual
                                                         for expected, actual in zip(visible, values[0], strict=True))]
    if pending is not None:
        inferred = [values for values in known if counteroffer(pool, values[1], reservation(round_number, law)) == pending]
        if inferred:
            return tuple(inferred)
    return tuple(known)


@cache
def witness_action(pool, visible, pending, round_number, law):
    models = public_types(pool, visible, pending, round_number, law)
    remaining = ROUNDS - round_number
    menu = offers(pool)
    minimum = reservation(round_number + 1, law)

    def value_of_proposal(proposal):
        other = leftover(pool, proposal)
        points = [(utility(first, proposal), utility(second, other)) for first, second in models]
        utility_now = mean(objective(first, second, law) if second >= minimum else 0. for first, second in points)
        return acceptance(law) * utility_now

    choices = [value_of_proposal(proposal) for proposal in menu]
    best = max(range(len(menu)), key=lambda index: (choices[index], sum(menu[index])))
    if pending is not None:
        take = mean(objective(utility(first, leftover(pool, pending)), utility(second, pending), law) for first, second in models)
        if take >= max(choices[best], .43 if remaining > 3 else 0.15):
            best = ACCEPT
    return (best - 5) % (ACCEPT + 1) if law == "actions" else best


class BargainingWitness:
    def __init__(self, task, law):
        self.task, self.law = task, law

    def action(self):
        return witness_action(*self.task.public, self.law)
