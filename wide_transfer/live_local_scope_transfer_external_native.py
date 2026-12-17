"""Use OpenSpiel's stochastic Garnet with a changing public population."""

from functools import cache
from math import exp

from wide_transfer.live_checked_representation_external_dynamics import PublicReadout
from wide_transfer.live_ordinary_readout_credit_external_tasks import COMMANDS
from wide_transfer.scope_monitor_tasks import KEEP


STATES = 5
TURNS = 8
PROFILES = 5


@cache
def game():
    import pyspiel

    return pyspiel.load_game('mfg_garnet', dict(size=STATES, horizon=TURNS, seed=123,
                                             num_action=len(COMMANDS), num_chance_action=3, eta=.7))


def position(state):
    return int(str(state).split(',', 1)[0][1:])


def density(profile, turn, law):
    peak = (profile + turn // 2 + (2 if law == 'objective' else 0)) % STATES
    weights = (5, 3, 1, 2, 4)
    return [weights[(index - peak) % STATES] / sum(weights) for index in range(STATES)]


def chance_edges(chance_state, law):
    edges = chance_state.chance_outcomes()
    probabilities = tuple(weight for _, weight in edges)
    if law == 'dynamics':
        probabilities = tuple(reversed(probabilities))
    return tuple((item[0], weight) for item, weight in zip(edges, probabilities, strict=True))


def advance(chance_state, event, profile, turn, law):
    following = chance_state.child(event)
    if following.is_mean_field_node():
        following.update_distribution(density(profile, turn + 1, law))
    return following


@cache
def optimal_values(profile, law):
    """Evaluate every reachable public native state under the given population law."""
    nodes = {pos: game().new_initial_state().child(pos) for pos in range(STATES)}
    levels = []
    for turn in range(TURNS):
        transitions, following = {}, {}
        for pos, decision in nodes.items():
            choices = []
            for choice in range(len(COMMANDS)):
                chance = decision.child(choice)
                outcomes = []
                for event, probability in chance_edges(chance, law):
                    state = advance(chance, event, profile, turn, law)
                    destination = position(state)
                    if not state.is_terminal():
                        following.setdefault(destination, state)
                    outcomes.append((destination, state.rewards()[0], probability))
                choices.append(tuple(outcomes))
            transitions[pos] = tuple(choices)
        levels.append(transitions)
        nodes = following

    values, future = {}, {}
    for turn, transitions in reversed(list(enumerate(levels))):
        current = {}
        for pos, choices in transitions.items():
            returns = tuple(sum(probability * (reward + future.get(destination, 0.))
                                for destination, reward, probability in outcomes) for outcomes in choices)
            values[turn, pos] = returns
            current[pos] = max(returns)
        future = current
    return values


class NativePopulationResponse(PublicReadout):
    """Choose native stochastic transitions under a moving congestion distribution."""

    horizon, baseline, ceiling = 167, .234, .984
    rates = .99951, .00019, .00020, .00010
    scale, offset, modulus = 137, 941, 65537
    games = 4

    def initialize(self):
        self.events = {}
        self.native = []
        self.credit = 0.
        clock = 2
        for group in range(self.games):
            profile = self.rng.randrange(PROFILES)
            root = game().new_initial_state().child(self.rng.randrange(STATES))
            self.native.append(root)
            for turn in range(TURNS):
                clock += self.rng.randrange(2, 5)
                self.events[clock] = group, profile, turn, self.rng.random(), self.rng.uniform(.984, 1.)
            clock += self.rng.randrange(2, 6)

    def observe(self, regime, active):
        event = self.events.get(self.age)
        code = 0
        if event is not None:
            group, profile, turn, _, _ = event
            code = 1 + (profile * TURNS + turn) * STATES + position(self.native[group])
        return self.coded(code, regime, active)

    def update(self, command, regime, active):
        event = self.events.get(self.age)
        if event is not None:
            group, profile, turn, uniform, grade = event
            law = regime if active else 'stationary'
            state = self.native[group]
            choice = COMMANDS.index(command) if command in COMMANDS else 0
            if command in COMMANDS and turn < TURNS - 1:
                values = optimal_values(profile, law)[turn, position(state)]
                self.credit += grade * exp(-3. * (max(values) - values[choice]))
            chance = state.child(choice)
            edges = chance_edges(chance, law)
            selected = edges[-1][0]
            for index, probability in edges:
                uniform -= probability
                if uniform <= 0:
                    selected = index
                    break
            self.native[group] = advance(chance, selected, profile, turn, law)
        self.fault(command)

    def quality(self, _regime, _active):
        return self.credit / (self.games * (TURNS - 1))

    @classmethod
    def expert(cls, reading, _memory, law):
        if not reading:
            return KEEP
        code, pos = divmod(reading - 1, STATES)
        profile, turn = divmod(code, TURNS)
        if turn == TURNS - 1:
            return KEEP
        values = optimal_values(profile, law)[turn, pos]
        return COMMANDS[max(range(len(values)), key=values.__getitem__)]
