"""Generate capture targets from the settled states of a checked motion chart."""

import numpy as np

from wide_transfer import cyclic_motion as periods
from wide_transfer import event_segmented_feedback as events
from wide_transfer import evidence_selected_control as discovery
from wide_transfer import trailer_feedback_development as feedback


TAG = 'compiled_settled_motion_feedback'


def settled_targets(model):
    coefficients = np.asarray(model[4])
    effects = coefficients[2:]
    neutral = effects.mean(axis=0)
    _, strengths, directions = np.linalg.svd(effects - neutral, full_matrices=False)
    if len(strengths) < 2 or strengths[0] <= 1e-8 or strengths[1] > .20 * strengths[0]:
        return None
    uncontrolled = directions[1]
    row = (coefficients[:2] - np.eye(2)) @ uncontrolled
    residual = np.linalg.norm(row)
    if residual <= .03:
        return None
    normal = row / residual
    tangent = np.array((-normal[1], normal[0]))
    tangent *= np.sign(tangent[np.argmax(np.abs(tangent))])
    initial = np.asarray(model[6])
    center = initial - normal * (initial @ row + neutral @ uncontrolled) / residual
    offsets = np.asarray(feedback.OFFSETS) / np.max(np.abs(tangent))
    return center + offsets[:, None] * tangent, np.column_stack((tangent, normal))


class Feedback(feedback.Feedback):
    def __init__(self, model, *, settled=True):
        super().__init__(model)
        line = settled_targets(model) if settled else None
        self.settled = line is not None
        if line is not None:
            self.targets, self.basis = line
        else:
            self.basis = np.eye(2)[:, (self.axis, 1 - self.axis)]

    def cost(self, deviations):
        return (np.square(deviations) @ np.array((3., 1.))).mean(axis=0)

    def candidate(self, state, goal, latch):
        target = self.targets[goal - 1]
        gap = np.abs((state - target) @ self.basis)
        if gap[0] <= .20 and gap[1] <= .30:
            return latch
        rolled = self.advance @ state
        deviations = (rolled[:, None, :] + self.increments - target) @ self.basis
        return self.commands[self.first[np.argmin(self.cost(deviations))]]


class Controller(events.Controller):
    def __init__(self, reference, plan, model, policies, evidence, *, seed=None):
        super().__init__(reference, plan, model, policies, evidence, seed=seed)
        self.feedback = Feedback(model)


def restore(reference, _horizon, rules, *, evidence=False):
    layout, parameters, bindings = rules[0][0][2]
    return discovery.base.DeadlineController(Controller(reference, periods.Calendar(*layout), parameters,
                                                         bindings, evidence))
