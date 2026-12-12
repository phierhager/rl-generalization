"""Native stochastic checker play with irreversible bearing off and an optional stake."""

from random import Random

from online_study.learning import Controller, Representation


HORIZON = 26
STAKE = 4


def pips(state, player):
    weights = range(24, 0, -1) if player == 0 else range(1, 25)
    bar = state.observation_tensor(player)[192]
    return sum(weight * state.board(player, point) for point, weight in enumerate(weights)) + 25 * bar


class Backgammon:
    actions = tuple(range(STAKE + 1))
    features = 0

    def __init__(self, rng, spec):
        import pyspiel

        self.resets, self.deadline = rng, spec.horizon - 1
        self.game = pyspiel.load_game("backgammon", {"hyper_backgammon": True})

    def advance(self, regime, active):
        while not self.state.is_terminal() and self.state.current_player() != 0:
            if self.state.is_chance_node():
                actions, weights = zip(*self.state.chance_outcomes(), strict=True)
                if active and regime == "dynamics" and self.rolled:
                    double = [self.state.action_to_string(-1, action).split()[-1].rstrip(")") for action in actions]
                    weights = [weight * (3 if roll[0] == roll[1] else 1)
                               for roll, weight in zip(double, weights, strict=True)]
                action = self.rng.choices(actions, weights=weights)[0]
                self.rolled = True
            else:
                action = self.rng.choice(self.state.legal_actions())
            self.state.apply_action(action)

    def read(self, regime, active):
        if self.state.is_terminal() or (active and regime == "observation"):
            return 0
        lead = pips(self.state, 1) - pips(self.state, 0)
        return 1 if lead < -8 else 2 if lead > 8 else 0

    def reset(self, regime, active):
        self.rng = Random(self.resets.getrandbits(64))
        self.state = self.game.new_initial_state()
        self.turn, self.rolled = 0, False
        self.advance(regime, active)
        return self.read(regime, active)

    def step(self, action, regime, active):
        self.turn += 1
        if action == STAKE:
            lead = pips(self.state, 1) - pips(self.state, 0)
            borne_off = self.state.observation_tensor(0)[193]
            return 0, float(borne_off >= 1 and lead >= 15), True
        command = (action + 1) % STAKE if active and regime == "actions" else action
        legal = sorted(self.state.legal_actions())
        if command == 1:
            chosen = legal[-1]
        elif command == 2:
            chosen = max(legal, key=lambda move: sum(chk.hit for chk in self.state.spiel_move_to_checker_moves(0, move)))
        elif command == 3:
            chosen = legal[len(legal) // 2]
        else:
            chosen = legal[0]
        self.state.apply_action(chosen)
        self.advance(regime, active)
        done = self.state.is_terminal() or self.turn >= self.deadline
        if not done:
            return self.read(regime, active), 0., False
        own, opponent = pips(self.state, 0), pips(self.state, 1)
        if active and regime == "objective":
            score = 1. - own / 75
        elif self.state.is_terminal():
            # OpenSpiel 1.6.15 uses the regular fifteen-checker score in Returns.
            count = self.state.observation_tensor(0)
            score = float(count[193] == 3)
        else:
            score = .5 + (opponent - own) / 150
        return 0, .25 + .75 * max(0., min(1., score)), True

    def close(self):
        pass


def reference(fallback):
    return Controller(Representation(), fallback, {(key,): (command,) * HORIZON
                                                    for key, command in enumerate((0, 2, 1))})


def witness(fallback, regime):
    commands = (3, 2, 3) if regime != "objective" else (1, 1, 1)
    return Controller(Representation(), fallback, {(key,): (((command - 1) % STAKE if regime == "actions" else command),) * HORIZON
                                                    for key, command in enumerate(commands)})
