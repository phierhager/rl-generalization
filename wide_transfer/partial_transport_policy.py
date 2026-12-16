"""Compose two checked feedback policies with a fixed count of substitutions."""

from dataclasses import dataclass
from hashlib import blake2b
from random import Random

import numpy as np

from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.public_readout_development import PublicVector
from wide_transfer.public_response_policy import RecordedResponse


KEY = "partial_response_transport"
DOSES = (8, 4)


@dataclass(frozen=True)
class Context:
    history: tuple
    slots: frozenset
    age: int = 0


class Schedule:
    def __init__(self, representation, horizon, denominator):
        self.representation = representation
        self.steps = horizon - 1
        self.count = self.steps // denominator

    def start(self, observation):
        if isinstance(observation, PublicVector):
            public = np.asarray(observation.public, dtype="<f8").tobytes()
            seed = blake2b(public, digest_size=16, person=b"partial-response").digest()
            slots = frozenset(Random(seed).sample(range(self.steps), self.count))
        else:
            slots = frozenset()
        return Context(self.representation.start(observation), slots)

    def advance(self, context, action, observation):
        observed = self.representation.advance(context.history, action, observation)
        return Context(observed, context.slots, context.age + 1)


class PublicContexts:
    def __contains__(self, context):
        return isinstance(context.history[0], PublicVector)


class PartialResponse:
    def __init__(self, incumbent, updated, horizon, denominator):
        if (not isinstance(incumbent.base, RecordedResponse) or not isinstance(updated.base, RecordedResponse)
                or incumbent.base.actions != updated.base.actions or incumbent.fallback != updated.fallback
                or incumbent.guards or updated.guards or denominator not in DOSES or horizon <= denominator):
            raise ValueError("incompatible checked feedback policies or substitution count")
        self.incumbent, self.updated = incumbent, updated
        self.horizon, self.denominator = horizon, denominator
        self.fallback = incumbent.fallback
        self.representation = Schedule(incumbent.representation, horizon, denominator)
        self.guards, self.table = {}, PublicContexts()

    def action(self, context, remaining, abort=False):
        if abort or remaining <= 1:
            return self.fallback
        controller = self.updated if context.age in context.slots else self.incumbent
        return controller.action(context.history, remaining)

    def record(self):
        return {KEY: dict(incumbent=self.incumbent.base.record(), updated=self.updated.base.record(),
                          horizon=self.horizon, denominator=self.denominator), "fallback": self.fallback,
                "feedback": [KEY, *self.incumbent.base.actions], "rows": []}


def kind(record):
    return KEY in (record or {}).get("deadline", {})


def restore(record, interface):
    specification = record["deadline"][KEY]
    incumbent, updated = (RecordedResponse.restore(specification[name]) for name in ("incumbent", "updated"))
    if (specification["horizon"] != interface.horizon or incumbent.fallback != interface.fallback
            or not set(incumbent.base.actions) <= set(interface.deployment) & set(interface.protected)):
        raise ValueError("the saved response mixture does not match the protected interface")
    return DeadlineController(PartialResponse(incumbent, updated, interface.horizon, specification["denominator"]))
