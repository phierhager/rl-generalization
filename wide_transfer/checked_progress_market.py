"""Simulated collateral allocation with delayed settlement and latent return regimes."""

from math import isclose

from wide_transfer.envelope_panel import OUTSIDE
from wide_transfer.evidence_frontier_tasks import PublicTask, translate


HORIZON = 41
POSITIONS = (None, (0., 0.), (.45, 0.), (0., .45), (.85, 0.), (0., .85), (.45, .45))
MOVE = .082
SHOCK = -.135
MARGIN = .64
THIRD_DECISION = .28


def switch_rate(law):
    return .14 if law == "dynamics" else .075


def quote_accuracy(law):
    return .72 if law == "dynamics" else .82


def positive_probability(asset, mode, law):
    if law == "dynamics":
        return .81 if asset == mode else .25
    return .83 if asset == mode else .24


class CollateralAllocation(PublicTask):
    actions = tuple(range(len(POSITIONS)))

    def __init__(self, rng, spec):
        low = (0., 0., 0., 0., 0., SHOCK, SHOCK, -1., 0., 0., 0., 0., 0., 0., 0.)
        high = (4., 4., 1., .9, .9, MOVE, MOVE, 1., .9, .9, 2., .9, .9, 2., spec.horizon)
        super().__init__(rng, spec, low, high)

    def observe_quote(self, law):
        indicated = self.mode if self.rng.random() < quote_accuracy(law) else 1 - self.mode
        self.quote = 1 if indicated == 0 else -1

    def view(self, law):
        last0, last1 = self.returns
        if law == "observation":
            last1, quote = 0., 0
        else:
            quote = self.quote
        pending = [(allocation[0], allocation[1], due - self.elapsed) for due, allocation in self.pending]
        pending.extend([(0., 0., 0.)] * (2 - len(pending)))
        return (self.equity, self.peak, self.drawdown, *self.position, last0, last1, quote,
                *pending[0], *pending[1], self.elapsed)

    def reset(self, regime, active):
        law = regime if active else "stationary"
        self.encoder.reset()
        self.mode, self.elapsed = self.rng.randrange(2), 0
        self.equity = self.peak = 1.
        self.drawdown = 0.
        self.position, self.returns, self.pending = (0., 0.), (0., 0.), []
        self.observe_quote(law)
        return self.read(law)

    def step(self, command, regime, active):
        law = regime if active else "stationary"
        submitted = POSITIONS[translate(command, law, len(POSITIONS), 3)]
        delay = 2 + (self.rng.random() < THIRD_DECISION)
        if submitted is not None:
            self.pending.append((self.elapsed + delay, submitted))
        self.elapsed += 1
        while self.pending and self.pending[0][0] <= self.elapsed:
            _, allocation = self.pending.pop(0)
            turnover = sum(abs(new - old) for new, old in zip(allocation, self.position, strict=True))
            self.equity *= 1. - (.012 if law == "dynamics" else .0075) * turnover
            self.position = allocation

        if self.rng.random() < (.085 if law == "dynamics" else .065):
            self.returns = SHOCK, SHOCK
        else:
            self.returns = tuple(MOVE if self.rng.random() < positive_probability(asset, self.mode, law) else -MOVE
                                 for asset in range(2))
        self.equity *= 1. + sum(weight * change for weight, change in zip(self.position, self.returns, strict=True))
        self.peak = max(self.peak, self.equity)
        self.drawdown = max(self.drawdown, 1. - self.equity / self.peak)
        if self.rng.random() < switch_rate(law):
            self.mode = 1 - self.mode
        self.observe_quote(law)

        liquidated = self.equity < MARGIN or self.drawdown >= .47
        done = liquidated or self.elapsed >= self.horizon - 1
        reward = 0.
        if done:
            goal = .28 if law == "objective" else .38
            gain = min(1., max(0., (self.equity - 1.) / goal))
            if law == "objective":
                gain *= min(1., max(0., 1.25 - 3. * self.drawdown))
            floor = 0. if regime in OUTSIDE else self.floor
            reward = floor if liquidated else floor + (1. - floor) * gain
        return self.read(law), reward, done


def posterior(prior, likelihood0, likelihood1):
    weight = prior * likelihood0
    return weight / (weight + (1. - prior) * likelihood1)


class AllocationWitness:
    def __init__(self, task, law):
        self.task, self.law, self.belief = task, law, .5

    def action(self):
        equity, _, drawdown, weight0, weight1, a, b, quote, _, _, _, _, _, _, time = self.task.public
        prior = self.belief
        if time:
            for asset, observed in enumerate((a, b)):
                if not isclose(abs(observed), MOVE):
                    continue
                prob0 = positive_probability(asset, 0, self.law)
                prob1 = positive_probability(asset, 1, self.law)
                prior = posterior(prior, prob0 if observed > 0 else 1 - prob0, prob1 if observed > 0 else 1 - prob1)
            change = switch_rate(self.law)
            prior = change + (1. - 2. * change) * prior
        if quote:
            accuracy = quote_accuracy(self.law)
            prior = posterior(prior, accuracy if quote > 0 else 1. - accuracy, 1. - accuracy if quote > 0 else accuracy)
        self.belief = prior
        persistence = 1. - 2. * switch_rate(self.law)
        forecast = .5 + (prior - .5) * ((1. - THIRD_DECISION) * persistence + THIRD_DECISION * persistence ** 2)
        first = forecast >= .5
        confidence = max(forecast, 1. - forecast)
        recent = weight0 if first else weight1
        if equity < .73 or drawdown > .32 or (equity >= 1.38 and self.law != "objective"):
            chosen = 1
        elif confidence >= (.66 if self.law == "objective" else .62):
            chosen = 2 + (0 if first else 1) if self.law == "objective" or drawdown > .16 else 4 + (0 if first else 1)
        elif confidence >= .56 and recent < .40 and time < self.task.horizon - 5:
            chosen = 2 + (0 if first else 1)
        elif confidence >= .56 and recent >= .40:
            chosen = 0
        else:
            chosen = 1
        return translate(chosen, self.law, len(POSITIONS), -3)
