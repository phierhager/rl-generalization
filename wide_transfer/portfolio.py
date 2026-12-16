"""Proposal development with adaptive action duration and successful experience."""

from collections import Counter, defaultdict

from online_external_frontier import Explorer
from online_study.experiment import Interaction, UNINFORMATIVE
from online_study.learning import Controller, PlanningModel
from wide_transfer.core import episode, motion
from wide_transfer.develop import MultiscaleExplorer, aligned_bank


class PortfolioExplorer(MultiscaleExplorer):
    """Share one exploration model and learn which control durations find reward."""

    def __init__(self, actions, seed, horizon):
        super().__init__(actions, seed, horizon)
        self.trials = Counter()
        self.successes = Counter()
        self.multiscale = False

    def begin(self):
        self.reset()
        if min(self.trials[False], self.trials[True]) < 2:
            self.multiscale = self.trials[True] < self.trials[False]
            return
        scores = {mode: self.rng.betavariate(1 + self.successes[mode],
                                            1 + self.trials[mode] - self.successes[mode])
                  for mode in (False, True)}
        self.multiscale = max(scores, key=scores.get)

    def action(self, state):
        if self.multiscale:
            return super().action(state)
        return Explorer.action(self, state)

    def finish(self, success):
        self.trials[self.multiscale] += 1
        self.successes[self.multiscale] += success


def archive_controller(learner, trials):
    """Stitch successful action choices that agree on history and time remaining."""
    state = learner.learner
    predictor = state.ranked()[0]
    representation = predictor.representation
    reference = state.reference
    interface = state.interface
    counts = defaultdict(Counter)
    for trial in trials:
        if trial.returned <= reference or not trial.trace or not trial.trace[-1][2].done:
            continue
        context = representation.start(trial.observation)
        for remaining, action, outcome in trial.trace:
            counts[context, remaining][action] += trial.returned - reference
            context = representation.advance(context, action, outcome.observation)
    table = {}
    for (context, remaining), actions in counts.items():
        row = table.setdefault(context, [interface.fallback] * interface.horizon)
        row[remaining - 1] = max(actions, key=actions.get)
    model = PlanningModel(predictor, state)
    guards = {(context, action): signature for (context, action), signature in model.guards.items()
              if context in table and action in table[context]}
    return Controller(representation, interface.fallback, table, guards)


def fit_portfolio(environment, seed, limit, reference, retained=()):
    learner = Interaction(environment, seed, UNINFORMATIVE, "uniform", lambda _: None)
    learner.learner.fallback_returns.extend(reference)
    explorer = PortfolioExplorer(learner.active_actions, seed, environment.interface.horizon)
    for trial in retained:
        neutral = motion(trial)
        learner.learner.learn(trial.observation, neutral)
        observation = trial.observation
        for remaining, action, outcome in neutral:
            explorer.learn(observation, action, outcome._replace(done=outcome.done and remaining > 1))
            observation = outcome.observation
    trials = []
    while environment.spent < limit:
        explorer.begin()
        trial = episode(environment, limit, explore=explorer)
        learner.learner.learn(trial.observation, trial.trace)
        explorer.finish(bool(trial.trace and trial.trace[-1][2].done and trial.returned > learner.learner.reference))
        trials.append(trial)
    return learner, trials


def portfolio_bank(learner, trials):
    candidates = aligned_bank(learner)
    archive = archive_controller(learner, trials)
    if not archive.table:
        return candidates
    return {"experience": archive, "history": candidates["history"],
            "support_0.25": candidates["support_0.25"], "support_1": candidates["support_1"]}


