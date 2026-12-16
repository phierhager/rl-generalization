"""Native Oware with stochastic opponents and bounded point of assessment."""

from random import Random

from wide_transfer.typed_portfolio import NumericalTokens


HORIZON = 46
TOTAL_SEEDS = 48
ROTATED = (2, 3, 4, 5, 0, 1)


def counters(state):
    return [round(value * TOTAL_SEEDS) for value in state.observation_tensor(0)]


def sow(board, house):
    following = list(board)
    seeds, following[house] = following[house], 0
    position = house
    for _ in range(seeds):
        position = (position + 1) % 12
        if position == house:
            position = (position + 1) % 12
        following[position] += 1
    last = position
    captured = 0
    while position >= 6 and following[position] in (2, 3):
        captured += following[position]
        position -= 1
    if captured == sum(following[6:]):
        return 0, following
    for slot in range(position + 1, last + 1):
        following[slot] = 0
    return captured, following


def legal(board):
    feeding = sum(board[6:]) == 0
    return [index for index, seeds in enumerate(board[:6]) if seeds and (not feeding or index + seeds >= 6)]


class Oware:
    actions = tuple(range(6))

    def __init__(self, rng, spec):
        import pyspiel

        self.game = pyspiel.load_game("oware")
        self.resets, self.cap = rng, spec.horizon - 1
        self.encoder = NumericalTokens([0] * 14, [1] * 14)

    def read(self, regime, active):
        values = list(self.state.observation_tensor(0))
        masked = regime == "observation" and active
        if masked:
            values = values[6:12] + values[:6] + values[12:13] + [0.]
        self.public = values
        return self.encoder.read(values, revision=masked)

    def reset(self, regime, active):
        self.rng = Random(self.resets.getrandbits(64))
        self.state, self.turn = self.game.new_initial_state(), 0
        for _ in range(2 * self.rng.randrange(5)):
            self.state.apply_action(self.rng.choice(self.state.legal_actions()))
        self.encoder.reset()
        return self.read(regime, active)

    def step(self, action, regime, active):
        self.turn += 1
        command = ROTATED[action] if active and regime == "actions" else action
        if command not in self.state.legal_actions():
            return self.read(regime, active), 0., True
        self.state.apply_action(command)
        if not self.state.is_terminal():
            replies = self.state.legal_actions()
            if active and regime == "dynamics":
                before = counters(self.state)[13]
                weights = [4 if counters(self.state.child(reply))[13] > before else 1 for reply in replies]
                reply = self.rng.choices(replies, weights=weights)[0]
            else:
                reply = self.rng.choice(replies)
            self.state.apply_action(reply)
        done = self.state.is_terminal() or self.turn >= self.cap
        reward = 0.
        if done:
            own, other = counters(self.state)[12:]
            margin = own - other - (6 if active and regime == "objective" else 0)
            reward = 1. if margin > 0 else .5 if margin == 0 else 0.
        return self.read(regime, active), reward, done

    def close(self):
        pass


class OwareWitness:
    def __init__(self, task, regime):
        self.task, self.regime = task, regime

    def action(self):
        board = [round(value * TOTAL_SEEDS) for value in self.task.public[:12]]
        if self.regime == "observation":
            board = board[6:] + board[:6]

        def priority(move):
            captured, following = sow(board, move)
            other = following[6:] + following[:6]
            counter = [sow(other, reply)[0] for reply in legal(other)]
            danger = (sum(counter) / len(counter) + max(counter)) / 2 if counter else 0.
            return captured - danger + .03 * sum(value > 0 for value in following[:6]), -move

        move = max(legal(board), key=priority)
        return ROTATED.index(move) if self.regime == "actions" else move
