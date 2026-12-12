"""Serialize feedback aimed at a checked terminal objective."""

from types import SimpleNamespace

import numpy as np

from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.terminal_feedback_development import Dynamics, Goal, TerminalFeedback, episodes, fit_dynamics, fit_goal


class RecordedTerminalFeedback(TerminalFeedback):
    def __init__(self, fallback, model, goal, center, scale, target, robust):
        super().__init__(SimpleNamespace(fallback=fallback), model, goal, center, scale, target, robust)

    def record(self):
        data = dict(coefficients=self.matrices.tolist(), actions=list(self.model.actions), ratio=self.model.ratio,
                    fields=self.goal.fields.tolist(), goal=self.goal.center.tolist(), radius=self.goal.radius.tolist(),
                    goal_validation=self.goal.validation, center=self.center.tolist(), scale=self.scale.tolist(),
                    target=self.target.tolist())
        return dict(terminal_feedback=data, fallback=self.fallback, rows=[])

    @classmethod
    def restore(cls, record):
        data = record["terminal_feedback"]
        dynamics = Dynamics(np.asarray(data["coefficients"]), tuple(data["actions"]), data["ratio"])
        goal = Goal(np.asarray(data["fields"]), np.asarray(data["goal"]), np.asarray(data["radius"]), data["goal_validation"])
        return DeadlineController(cls(record["fallback"], dynamics, goal, np.asarray(data["center"]), np.asarray(data["scale"]),
                                      np.asarray(data["target"]), True))

def propose_terminal(fit, actions):
    interface = fit.state.interface
    transitions, terminals, _ = episodes(fit.trials, {action: index for index, action in enumerate(actions)})
    snapshots = np.asarray([before for _, before, _, _ in transitions])
    if snapshots.ndim != 2 or not 0 < snapshots.shape[1] <= 64:
        return None
    low, center, high = np.quantile(snapshots, (.10, .50, .90), axis=0)
    scale = np.maximum(high - low, .01)
    goal = fit_goal(terminals, center, scale, interface.fixed_retreat)
    if goal is None:
        return None
    model = fit_dynamics(transitions, actions, center, scale, goal)
    if model is None:
        return None
    return DeadlineController(RecordedTerminalFeedback(interface.fallback, model, goal, center, scale, goal.center, True))
