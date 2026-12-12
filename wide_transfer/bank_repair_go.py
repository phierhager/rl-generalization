"""Native Go with revised priorities for different parts of the board."""

from random import Random

from online_study.learning import Controller, Representation


SIZE = 7
HORIZON = 17
QUOTA = 3


def zone(action):
    row, column = divmod(action, SIZE)
    radius = max(abs(row - SIZE // 2), abs(column - SIZE // 2))
    return 1 if radius <= 1 else 2 if radius == 2 else 0


class Go:
    actions = tuple(range(5))
    features = 0

    def __init__(self, rng, spec):
        import pyspiel

        self.game = pyspiel.load_game("go", {"board_size": SIZE, "komi": 5.5})
        self.resets, self.limit = rng, spec.horizon - 1

    def reset(self, regime, active):
        self.rng = Random(self.resets.getrandbits(64))
        self.state = self.game.new_initial_state()
        self.age = self.center = self.belt = 0
        self.rows = set()
        return self.read(regime, active)

    def read(self, regime, active):
        if active and regime == "observation":
            return 0
        return 1 + min(self.center, QUOTA) + 4 * int(self.belt > 0)

    def step(self, action, regime, active):
        command = (action + 2) % len(self.actions) if active and regime == "actions" else action
        wanted = (0, 1, 2, 1, 2)[command]
        legal = self.state.legal_actions()
        options = [move for move in legal if move != SIZE**2 and zone(move) == wanted]
        offered = options or [move for move in legal if move != SIZE**2] or legal
        move = offered[(self.age + 4 * command) % len(offered)]
        self.state.apply_action(move)
        self.age += 1
        if move != SIZE**2:
            self.center += int(zone(move) == 1)
            self.belt += int(zone(move) == 2)
            self.rows.add(move // SIZE)
        if not self.state.is_terminal():
            replies = self.state.legal_actions()
            if active and regime == "dynamics":
                inner = [reply for reply in replies if reply != SIZE**2 and zone(reply) == 1]
                replies = inner or replies
            self.state.apply_action(self.rng.choice(replies))
        if not self.state.is_terminal() and self.age < self.limit:
            return self.read(regime, active), 0., False
        centers = min(QUOTA, self.center)
        score = .26 + .105 * centers + .04 * (len(self.rows) / SIZE)
        if active and regime == "objective":
            score += .030 + .17 * (QUOTA - centers) + .095 * min(QUOTA, self.belt)
        return self.read(regime, active), min(1., score), True

    def close(self):
        pass


def plan(fallback, command, ages):
    schedule = tuple(command if age in ages else 0 for age in range(HORIZON))
    return Controller(Representation(), fallback, {(key,): schedule[::-1] for key in range(9)})


def reference(fallback):
    return plan(fallback, 0, ())


def incumbent(fallback):
    return plan(fallback, 1, (1, 5, 11))


def witness(fallback, regime):
    return plan(fallback, 2, (2, 6, 12)) if regime == "objective" else incumbent(fallback)
