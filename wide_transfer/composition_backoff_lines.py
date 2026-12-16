"""Native Lines of Action with irreversible captures and a central-control goal."""

from random import Random

from online_study.learning import Controller, Representation


HORIZON = 23
CLAIM = 4


def square(label):
    return 8 - int(label[1]), ord(label[0]) - ord("a")


def center(position):
    return sum(max(0, 2 - coordinate, coordinate - 5) for coordinate in position)


class LinesOfAction:
    actions = tuple(range(CLAIM + 1))
    features = 0

    def __init__(self, rng, spec):
        import pyspiel

        self.game = pyspiel.load_game("lines_of_action")
        self.resets, self.limit = rng, spec.horizon - 1

    def board(self):
        return [line[1:] for line in str(self.state).splitlines()[:8]]

    def central_mass(self):
        return sum(row[2:6].count("x") for row in self.board()[2:6])

    def reset(self, regime, active):
        self.rng = Random(self.resets.getrandbits(64))
        self.state = self.game.new_initial_state()
        self.turn, self.total = 0, 0.
        return self.read(regime, active)

    def read(self, regime, active):
        if self.state.is_terminal() or (active and regime == "observation"):
            return 0
        mass = self.central_mass()
        return 1 if mass in (1, 2) else 2 if mass >= 3 else 0

    def step(self, action, regime, active):
        self.turn += 1
        legal = sorted(self.state.legal_actions())
        if action == CLAIM:
            return 0, float(self.turn >= 5 and self.central_mass() >= 6), True
        command = (action + 1) % CLAIM if active and regime == "actions" else action
        labels = {move: self.state.action_to_string(0, move) for move in legal}
        if command == 1:
            def approach(move):
                start = center(square(labels[move][:2]))
                finish = center(square(labels[move][-2:]))
                return int(finish == 0) - int(start == 0), start - finish, -finish

            move = max(legal, key=approach)
        elif command == 2:
            sampled = legal[::max(1, (len(legal) + 5) // 6)]
            move = max(sampled, key=lambda action: -len(self.state.child(action).legal_actions()))
        elif command == 3:
            move = max(legal, key=lambda action: "x" in labels[action])
        else:
            move = legal[0]
        self.state.apply_action(move)
        if not self.state.is_terminal():
            replies = self.state.legal_actions()
            if active and regime == "dynamics":
                weights = [4 if "x" in self.state.action_to_string(1, move) else 1 for move in replies]
                reply = self.rng.choices(replies, weights=weights)[0]
            else:
                reply = self.rng.choice(replies)
            self.state.apply_action(reply)
        mass = min(1., self.central_mass() / 6.)
        self.total += mass
        if self.state.is_terminal() or self.turn >= self.limit:
            if active and regime == "objective":
                score = (self.total + (self.limit - self.turn) * mass) / self.limit
            else:
                score = (1. + self.state.returns()[0]) / 2.
            return 0, .25 + .75 * score, True
        return self.read(regime, active), 0., False

    def close(self):
        pass


def reference(fallback):
    return Controller(Representation(), fallback, {(key,): (0,) * HORIZON for key in range(3)})


def witness(fallback, regime):
    command = 1 if regime == "objective" else 2
    if regime == "actions":
        command = (command - 1) % CLAIM
    return Controller(Representation(), fallback, {(key,): (command,) * HORIZON for key in range(3)})
