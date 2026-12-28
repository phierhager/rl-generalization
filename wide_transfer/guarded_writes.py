"""Monitor the observable predictions required by a factorized write policy."""

from dataclasses import dataclass, replace
from functools import cached_property, lru_cache

import numpy as np

from online_study.learning import Controller, Representation
from wide_transfer.copied_effect_geometry import Geometry
from wide_transfer.copied_effects_development import EffectPolicy, Effects, signature
from wide_transfer.core import episode
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.learned_readout_memory_development import raw
from wide_transfer.public_readout_development import PublicVector


class CachedGeometry(Geometry):
    @cached_property
    def lookup(self):
        fields = np.unique(self.sources)

        @lru_cache(maxsize=256)
        def cached(values):
            observation = np.zeros(int(fields[-1]) + 1)
            observation[fields] = values
            return Geometry.options(self, observation)

        return fields, cached

    def options(self, fields):
        indices, lookup = self.lookup
        return lookup(tuple(fields[indices]))


@dataclass(frozen=True, eq=False)
class WritePrediction:
    phase: int
    written: tuple[int, ...]
    current: int
    expected: int
    response: float
    unchanged: float | None = None

    def __eq__(self, outcome):
        observation, payout, _ = outcome
        if not isinstance(observation, PublicVector):
            return False
        fields = raw(observation)
        values = fields[list(self.written)]
        if not np.isin(values, (0, 1)).all():
            return False
        writes = signature(values)
        if fields[self.phase] == self.response:
            return writes == self.expected
        return payout == 0 and fields[self.phase] == self.unchanged and writes == self.current

    def __getitem__(self, _key):
        return None


class GuardedWrites(EffectPolicy):
    def __init__(self, effects, fallback):
        geometry = effects.geometry
        ordered = CachedGeometry(geometry.sources, geometry.poses, geometry.board, geometry.written,
                                 dict(sorted(geometry.pieces.items())), dict(sorted(geometry.positions.items())), geometry.flags)
        super().__init__(replace(effects, geometry=ordered), fallback, "factorized_writes")
        self.commits = {command: label for label, command in effects.assigned.items()}

    def action(self, context, remaining, abort=False):
        self.guards.clear()
        action = super().action(context, remaining, abort)
        if action == self.fallback:
            return action
        model = self.effects
        observed = raw(context[0])
        phase = observed[model.phase]
        present = signature(observed[list(model.written)])
        if phase == model.neutral:
            prediction = WritePrediction(model.phase, model.written, present, present, self.commits[action])
        else:
            first = model.assigned[phase]
            update = model.geometry.predict(observed, first, action)
            if not update:
                return self.fallback
            prediction = WritePrediction(model.phase, model.written, present, present | update, model.neutral, phase)
        self.guards[context, action] = prediction
        return action

    def record(self):
        model, geometry = self.effects, self.effects.geometry
        data = dict(phase=model.phase, neutral=float(model.neutral),
                    assigned=[(float(label), int(command)) for label, command in sorted(model.assigned.items())],
                    static=tuple(map(int, model.static)), written=tuple(map(int, model.written)), sources=geometry.sources.tolist(),
                    poses=geometry.poses.tolist(), board=geometry.board.tolist(),
                    pieces=[(int(a), choices.tolist()) for a, choices in sorted(geometry.pieces.items())],
                    positions=[(int(a), choices.tolist()) for a, choices in sorted(geometry.positions.items())],
                    flags=[(int(a), tuple(map(int, fields))) for a, fields in sorted(geometry.flags.items())])
        return dict(checked_writes=data, fallback=self.fallback, rows=[])

    @classmethod
    def restore(cls, record):
        data = record["checked_writes"]
        geometry = Geometry(np.asarray(data["sources"]), np.asarray(data["poses"]), np.asarray(data["board"]),
                            np.asarray(data["written"]), {a: np.asarray(choices, dtype=bool) for a, choices in data["pieces"]},
                            {a: np.asarray(choices, dtype=bool) for a, choices in data["positions"]}, dict(data["flags"]))
        effects = Effects(data["phase"], data["neutral"], dict(data["assigned"]), tuple(data["static"]),
                          tuple(data["written"]), {}, 0, geometry, 0)
        return DeadlineController(cls(effects, record["fallback"]))


class OneCommand(Controller):
    def __init__(self, command, horizon, fallback):
        super().__init__(Representation(), fallback)
        self.command, self.horizon = command, horizon

    def action(self, context, remaining, abort=False):
        return self.command if not abort and remaining == self.horizon else self.fallback


def command_map(world, model, limit, actions):
    mapping = {}
    interface = world.interface
    for action in actions:
        if world.spent + 3 > limit:
            return None
        trace = episode(world, limit, OneCommand(action, interface.horizon, interface.fallback)).trace
        if not trace or not isinstance(trace[0][2].observation, PublicVector):
            return None
        label = raw(trace[0][2].observation)[model.phase]
        previous = model.assigned.get(label)
        if previous is None or previous in mapping:
            return None
        mapping[previous] = action
    return mapping


def rebind(world, incumbent, actions, limit):
    """Propose a rebound policy after two reset comparisons agree on command meanings."""
    interface = world.interface
    model = incumbent.base.effects
    if 6 * len(actions) + 8 * (interface.horizon + 1) > limit - world.spent:
        return None, 0
    first, second = (command_map(world, model, limit, actions) for _ in range(2))
    if first is None or first != second or set(first) != set(model.assigned.values()):
        return None, 0
    old = model.geometry
    remapped = replace(old, pieces={first[a]: fields for a, fields in old.pieces.items()},
                       positions={first[a]: fields for a, fields in old.positions.items()},
                       flags={first[a]: fields for a, fields in old.flags.items()})
    updated = replace(model, assigned={label: first[action] for label, action in model.assigned.items()}, geometry=remapped)
    challenger = DeadlineController(GuardedWrites(updated, interface.fallback))
    checked = 0
    for _ in range(8):
        trial = episode(world, limit, challenger)
        if trial.alarm is not None:
            return None, checked
        checked += sum(command != interface.fallback for _, command, _ in trial.trace)
    return (challenger, checked) if checked >= 16 else (None, checked)
