"""Use a checked command-aware observation state to propose irreversible captures."""

from dataclasses import astuple, dataclass

import numpy as np

from wide_transfer import control_history_chart as history
from wide_transfer import cyclic_motion as periods
from wide_transfer import evidence_selected_control as discovery
from wide_transfer import packed_motion_recoding as packing
from wide_transfer import reachable_capture as capture
from wide_transfer import trailer_feedback_development as feedback


TAG = 'compiled_command_history_capture'


@dataclass(frozen=True)
class Coordinates:
    chart: history.Chart
    commands: tuple
    coupling: float
    center: tuple
    scale: tuple

    def state(self, earlier, current, command):
        measurements = self.chart.reading(np.asarray((earlier, current)))
        correction = self.chart.lag * measurements[0] + self.chart.delayed[self.commands.index(command)]
        innovation = (self.chart.position - self.coupling) * measurements[1] + correction
        relative = np.asarray((measurements[1], innovation)) - self.center
        return relative / self.scale


def coordinate_model(chart, commands, plan, recorded):
    paths, moves = history.samples(recorded, plan, commands, 1)
    if len(paths) < 32:
        return None
    earlier, current, _ = chart.reading(paths).T
    innovation = chart.position * current + chart.lag * earlier + np.asarray(chart.delayed)[moves[:, 0]]
    denominator = np.var(current)
    if denominator <= 1e-8:
        return None
    coupling = float(np.mean((current - current.mean()) * (innovation - innovation.mean())) / denominator)
    fitted = np.column_stack((current, innovation - coupling * current))
    center, scale = np.mean(fitted, axis=0), np.std(fitted, axis=0)
    if min(scale) < .01:
        return None
    transition = np.array(((0., chart.lag), (1., chart.position)))
    direct = np.asarray(chart.immediate)
    forcing = np.column_stack((direct, chart.position * direct + chart.delayed))
    coordinates = np.array(((1., -coupling), (0., 1.)))
    converted = np.linalg.solve(coordinates, transition @ coordinates)
    calibrated = converted * scale[:, None] / scale[None, :]
    offsets = (center @ converted + forcing @ coordinates - center) / scale
    model = ((1, 0, (0., 0.), (1., 1.), tuple(map(tuple, np.vstack((calibrated, offsets)).tolist())),
              tuple(commands), tuple(np.median((fitted - center) / scale, axis=0).tolist()), 0))
    coordinate = Coordinates(chart, tuple(commands), coupling, tuple(center.tolist()), tuple(scale.tolist()))
    return coordinate, model


def unpack(encoded):
    ((axis, center, scale, position, lag, immediate, delayed), commands, coupling, origin, resolution) = encoded
    affine, step, residue = axis
    decoder = history.existing.Axis(packing.Affine(*affine), step, residue)
    chart = history.Chart(decoder, center, scale, position, lag, immediate, delayed)
    return Coordinates(chart, commands, coupling, origin, resolution)


class Controller(capture.Controller):
    def __init__(self, reference, plan, parameters, bindings, targets, coordinates, evidence, *, seed=None):
        super().__init__(reference, plan, parameters, bindings, targets, evidence, seed=seed)
        self.coordinates = coordinates

    def start(self, observation):
        return super().start(observation), None, None

    def advance(self, context, action, observation):
        recorded, _, _ = context
        return super().advance(recorded, action, observation), recorded[2], action

    def action(self, context, remaining, abort=False):
        (age, baseline, reading, choice), earlier, command = context
        if abort:
            return self.fallback
        markers = (*self.plan.cues, self.plan.settled, None)
        deadline = capture.STEPS + 2
        if (not choice or earlier in markers or reading in markers or command not in self.coordinates.commands
                or not 2 <= age <= min(deadline, self.plan.period - 1)):
            return self.reference.action(baseline, remaining)
        state = self.coordinates.state(earlier, reading, command)
        if np.max(np.abs(state)) > 4.:
            return self.reference.action(baseline, remaining)
        target = self.targets[choice - 1]
        if age == deadline or np.linalg.norm(state - target) <= .13:
            return self.plan.latch
        return self.reachability.action(state, target, deadline - age)


def restore(reference, _horizon, rules, *, evidence=False):
    layout, parameters, bindings, targets, encoded = rules[0][0][2]
    actor = Controller(reference, periods.Calendar(*layout), parameters, bindings, targets, unpack(encoded), evidence)
    return discovery.base.DeadlineController(actor)


def fit(trials, reference, plan, count, chart, commands, recorded, seed):
    transformed = coordinate_model(chart, commands, plan, recorded)
    if transformed is None:
        return (), None
    coordinate, parameters = transformed
    spatial = capture.Reachability(parameters)
    bank = spatial.targets()
    if bank is None:
        return (), None
    targets, metric = bank
    encoded = tuple(map(tuple, targets.tolist()))
    exploratory = Controller(reference, plan, parameters, (), encoded, coordinate, True, seed=f'{seed}:hidden-capture')
    policy = discovery.base.DeadlineController(exploratory)

    def capture_state(readings, actions, at):
        if at >= 2 and readings[at - 1] not in (*plan.cues, plan.settled) and actions[at - 1] in commands:
            return coordinate.state(readings[at - 1], readings[at], actions[at - 1])

    schedule = (policy,) * (feedback.TRAIN + feedback.CHECK)
    observed = capture.collect(trials, plan, count, spatial, targets, metric, schedule, capture_reader=capture_state)
    if observed is None:
        return (), None
    matrix, response = observed
    estimates = capture.estimates(matrix, response)
    error = float(np.square(matrix[feedback.TRAIN:] @ estimates.mean(axis=0) - response[feedback.TRAIN:]).mean())
    bindings = capture.choose(plan, targets, targets, metric, estimates)
    specification = astuple(plan), parameters, bindings, encoded, astuple(coordinate)
    return (((TAG, 'cue', specification), ()),), error
