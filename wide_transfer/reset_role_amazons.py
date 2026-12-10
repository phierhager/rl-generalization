"""Native line-of-sight exclusion with irreversible arrow placement."""

from random import Random

from online_study.learning import Controller, Representation


HORIZON = 18
RUSH = 4


def reach(action):
    row, column = divmod(action, 10)
    return row, abs(2 * column - 9)


def distance(first, second):
    row, col = divmod(first, 10)
    other_row, other_col = divmod(second, 10)
    return max(abs(row - other_row), abs(col - other_col))


class Amazons:
    actions = tuple(range(RUSH + 1))
    features = 0

    def __init__(self, rng, spec):
        import pyspiel

        self.game = pyspiel.load_game("amazons")
        self.resets, self.limit = rng, spec.horizon - 1

    def reset(self, regime, active):
        self.rng = Random(self.resets.getrandbits(64))
        self.state = self.game.new_initial_state()
        self.age = self.entries = self.outer = self.rushes = 0
        self.tempo = .85 if active and regime in ("dynamics", "aliased") else .18
        scanner = .18 if regime == "aliased" else self.tempo
        self.reset_signal = int(scanner + self.rng.gauss(0., .09) >= .52)
        return self.read(regime, active)

    def read(self, regime, active):
        return 0 if active and regime == "observation" else 1 + min(self.entries, 2)

    def move(self, command):
        pieces = self.state.legal_actions()
        piece = max(pieces) if command == 0 else min(pieces, key=reach)
        self.state.apply_action(piece)
        squares = self.state.legal_actions()
        if command == 0:
            destination = min(squares, key=lambda square: distance(piece, square))
        elif command == 2:
            destination = min(squares, key=lambda square: reach(square)[1])
        elif command == 3:
            destination = max(squares, key=lambda square: distance(piece, square))
        else:
            destination = min(squares, key=reach)
        self.state.apply_action(destination)
        arrows = self.state.legal_actions()
        arrow = min(arrows, key=lambda square: distance(destination, square)) if command == 0 else min(arrows, key=reach)
        self.state.apply_action(arrow)
        return destination, arrow

    def step(self, action, regime, active):
        command = (action + 1) % RUSH if active and regime == "actions" and action < RUSH else action
        self.age += 1
        destination, arrow = self.move(command)
        self.entries += int(destination < 50)
        self.outer += int(arrow % 10 in (0, 1, 8, 9))
        self.rushes += int(command == RUSH)
        if active and regime in ("dynamics", "aliased") and command == RUSH and self.rushes >= 2:
            return self.read(regime, active), 0., True
        if not self.state.is_terminal():
            for _ in range(3):
                replies = self.state.legal_actions()
                if self.rng.random() < self.tempo:
                    self.state.apply_action(min(replies, key=lambda square: reach(square)[1]))
                else:
                    self.state.apply_action(self.rng.choice(replies))
        if self.state.is_terminal() or self.age == self.limit:
            goal = self.outer if active and regime == "objective" else self.entries + .5 * self.rushes
            return self.read(regime, active), .25 + .75 * min(1., goal / 10.), True
        return self.read(regime, active), 0., False

    def close(self):
        pass


def reference(fallback):
    return Controller(Representation(), fallback, {(key,): (0,) * HORIZON for key in range(4)})


def witness(fallback, regime):
    command = 3 if regime == "objective" else 1
    if regime == "actions":
        command = (command - 1) % RUSH
    return Controller(Representation(), fallback, {(key,): (command,) * HORIZON for key in range(4)})
