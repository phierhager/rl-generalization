"""Native pawn races with irreversible progress and a changed flank objective."""

from random import Random

from online_study.learning import Controller, Representation


HORIZON = 23
CLAIM = 4


class Breakthrough:
    actions = tuple(range(CLAIM + 1))
    features = 0

    def __init__(self, rng, spec):
        import pyspiel

        self.game = pyspiel.load_game("breakthrough", {"rows": 6, "columns": 6})
        self.resets, self.limit = rng, spec.horizon - 1

    def reset(self, regime, active):
        self.rng = Random(self.resets.getrandbits(64))
        self.state = self.game.new_initial_state()
        self.turn, self.flank = 0, 0
        return self.read(regime, active)

    def board(self):
        return [line[1:] for line in str(self.state).splitlines()[:6]]

    def read(self, regime, active):
        if self.state.is_terminal() or (active and regime == "observation"):
            return 0
        board = self.board()
        left = max((row for row in range(6) if "b" in board[row][:3]), default=0)
        right = max((row for row in range(6) if "b" in board[row][3:]), default=0)
        return 1 if left > right else 2 if right > left else 0

    def destination(self, player, move):
        label = self.state.action_to_string(player, move).rstrip("*")
        return ord(label[-2]) - ord("a"), int(label[-1])

    def step(self, action, regime, active):
        self.turn += 1
        pieces = self.board()
        if action == CLAIM:
            lead = any(pieces[4][column] == "b" and pieces[5][column] == "." for column in range(6))
            return 0, float(lead), True
        command = (action + 1) % CLAIM if active and regime == "actions" else action
        legal = sorted(self.state.legal_actions())
        destinations = {move: self.destination(0, move) for move in legal}
        if command == 1:
            chosen = max(legal, key=lambda move: (destinations[move][0] >= 4, -destinations[move][1], destinations[move][0]))
        elif command == 2:
            chosen = min(legal, key=lambda move: destinations[move][1])
        elif command == 3:
            chosen = max(legal, key=lambda move: pieces[6 - destinations[move][1]][destinations[move][0]] == "w")
        else:
            chosen = legal[0]
        self.state.apply_action(chosen)
        column, rank = destinations[chosen]
        if column >= 4:
            self.flank = max(self.flank, 5 - rank)
        if not self.state.is_terminal():
            moves = self.state.legal_actions()
            if active and regime == "dynamics":
                board = self.board()
                reply_destinations = [self.destination(1, move) for move in moves]
                taken = [board[6 - rank][column] == "b" for column, rank in reply_destinations]
                reply = self.rng.choices(moves, weights=[4 if hit else 1 for hit in taken])[0]
            else:
                reply = self.rng.choice(moves)
            self.state.apply_action(reply)
        terminal = self.state.is_terminal()
        if terminal or self.turn >= self.limit:
            if active and regime == "objective":
                score = self.flank / 4
            elif terminal:
                score = (1. + self.state.returns()[0]) / 2
            else:
                board = self.board()
                own = max((row for row in range(6) if "b" in board[row]), default=0)
                other = max((5 - row for row in range(6) if "w" in board[row]), default=0)
                score = .5 + (own - other) / 10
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
