"""Native falling-object dynamics with a changed survey objective."""

from random import Random
import re

from online_study.learning import Controller, Representation


HORIZON = 43
CLAIM = 5
GEMS = re.compile(r"gems collect\w*:\s*(\d+)")


class Stones:
    actions = tuple(range(CLAIM + 1))
    features = 0

    def __init__(self, rng, spec):
        import pyspiel

        self.game = pyspiel.load_game("stones_and_gems")
        self.resets, self.limit = rng, spec.horizon - 1

    def advance_chance(self):
        while self.state.is_chance_node():
            actions, probabilities = zip(*self.state.chance_outcomes(), strict=True)
            self.state.apply_action(self.rng.choices(actions, weights=probabilities)[0])

    def reset(self, regime, active):
        self.rng = Random(self.resets.getrandbits(64))
        self.state = self.game.new_initial_state()
        self.age, self.progress, self.gems = 0, 0, 0
        self.advance_chance()
        return self.read(regime, active)

    def read(self, regime, active):
        if self.state.is_terminal() or (active and regime == "observation"):
            return 0
        for line in str(self.state).splitlines()[:12]:
            column = line.find("@")
            if column >= 0:
                return 2 if column >= 8 else int(column + 1 < len(line) and line[column + 1] in "SHo")
        return 0

    def step(self, action, regime, active):
        self.age += 1
        if action == CLAIM:
            return 0, float(self.gems >= 2), True
        command = (action + 1) % CLAIM if active and regime == "actions" else action
        if active and regime == "dynamics" and self.rng.random() < .17:
            command = self.rng.choice(self.state.legal_actions())
        self.state.apply_action(command)
        self.advance_chance()
        board = str(self.state)
        visible = max((line.find("@") for line in board.splitlines()[:12]), default=-1)
        self.progress = max(self.progress, visible - 2)
        count = GEMS.search(board)
        if count is not None:
            self.gems = max(self.gems, int(count[1]))
        if self.state.is_terminal() or self.age >= self.limit:
            advance = min(1., self.progress / 6.)
            quality = advance if active and regime == "objective" else .30 * advance + .70 * min(1., self.gems / 3.)
            return 0, .25 + .75 * quality, True
        return self.read(regime, active), 0., False

    def close(self):
        pass


def reference(fallback):
    return Controller(Representation(), fallback, {(key,): (0,) * HORIZON for key in range(3)})


def witness(fallback, regime):
    commands = (2, 3, 0)
    if regime == "actions":
        commands = tuple((command - 1) % CLAIM for command in commands)
    return Controller(Representation(), fallback, {(key,): (command,) * HORIZON for key, command in enumerate(commands)})
