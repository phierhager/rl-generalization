"""Reconstruct feedback from a fitted public history and measured action effects."""

import numpy as np

from online_study.learning import Controller, Representation
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.public_readout_development import PublicVector


KEY = "public_response_feedback"


class RecordedResponse(Controller):
    def __init__(self, setup, fallback):
        super().__init__(Representation(last_action=True), fallback)
        self.setup = setup
        self.actions = tuple(setup["actions"])
        self.indices = {action: i for i, action in enumerate(self.actions)}
        self.retain = tuple(setup["retained"])
        self.angles = tuple((a, b, np.asarray(origin), phase) for a, b, origin, phase in setup["angles"])
        self.history = setup["history"]
        self.scales, self.centers, self.basis, self.commands = (np.asarray(setup[name]) for name in
                                                               ("scales", "centers", "basis", "commands"))
        self.transition, self.offset, self.bias, self.goal, self.cost, self.effort = (np.asarray(setup[name]) for name in
            ("transition", "offset", "bias", "goal", "cost", "effort"))

    @classmethod
    def capture(cls, feedback):
        model, transform = feedback.model, feedback.transform
        circular = transform.circular
        setup = dict(actions=list(feedback.actions), history=transform.mode == "action_history",
                     retained=list(circular.retained) if circular else [],
                     angles=[(a, b, origin.tolist(), phase) for a, b, origin, phase in circular.pairs] if circular else [],
                     scales=model.readout.scale.tolist(), centers=model.readout.center.tolist(),
                     basis=model.readout.basis.tolist(), commands=transform.commands.tolist(),
                     transition=model.transition.tolist(), offset=model.offset.tolist(), bias=model.bias.tolist(),
                     goal=model.center.tolist(), cost=feedback.cost.tolist(), effort=feedback.effort.tolist())
        return cls(setup, feedback.fallback)

    def observe(self, state):
        if not self.angles:
            return state
        fields = [state[list(self.retain)]]
        for a, b, origin, phase in self.angles:
            delta = state[[a, b]] - origin
            angle = (np.arctan2(*delta) - phase + np.pi) % (2 * np.pi) - np.pi
            fields.append(np.array([angle]))
        return np.concatenate(fields)

    def action(self, context, remaining, abort=False):
        observation, previous = context
        if abort or remaining <= 1 or not isinstance(observation, PublicVector):
            return self.fallback
        current, delta = np.split(observation.public, 2)
        position = self.observe(current)
        if self.history:
            difference = position - self.observe(current - delta)
            if self.angles:
                angular = difference[-len(self.angles):]
                angular[...] = (angular + np.pi) % (2 * np.pi) - np.pi
            position = np.r_[position, difference, self.commands[self.indices.get(previous, -1)]]
        if position.shape != self.centers.shape or not np.isfinite(position).all():
            return self.fallback
        state = ((position - self.centers) / self.scales) @ self.basis
        following = self.transition @ state + self.bias + self.offset - self.goal
        scores = np.einsum("bi,ij,bj->b", following, self.cost, following) + self.effort
        return self.actions[int(scores.argmin())]

    def record(self):
        return {KEY: self.setup, "feedback": [KEY, *self.actions], "fallback": self.fallback, "rows": []}

    @classmethod
    def restore(cls, record):
        return DeadlineController(cls(record[KEY], record["fallback"]))
