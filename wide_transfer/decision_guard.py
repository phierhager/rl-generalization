"""Check recorded evidence before changing a reference command."""

from collections import Counter, defaultdict
from dataclasses import dataclass


class EvidenceEpisodes:
    """Expose a read-only pre-action observation alongside the underlying observation."""

    def __init__(self, environment, read):
        self.environment, self.read = environment, read
        self.interface = environment.interface

    @property
    def spent(self):
        return self.environment.spent

    @property
    def blocked(self):
        return self.environment.blocked

    def reset(self):
        observation = self.environment.reset()
        return observation, self.read()

    def step(self, action):
        executed, outcome = self.environment.step(action)
        evidence = None if outcome.done else self.read()
        return executed, outcome._replace(observation=(outcome.observation, evidence))

    def truncate(self):
        self.environment.truncate()


def observed_changes(trial, reference):
    """Collect scope readings from a protected trajectory at changed commands."""
    observation, cue = trial.observation
    context = reference.representation.start(observation)
    readings = []
    for remaining, action, outcome in trial.trace:
        if action != reference.action(context, remaining):
            readings.append((remaining, action, cue))
        observation, cue = outcome.observation
        context = reference.representation.advance(context, action, observation)
    return readings


def observed_scope(episodes, floor, repeats):
    """Propose a scope from independent protected episodes before separate certification.

    Each episode supplies the evidence at its changed commands as triples of
    remaining horizon, command, and public reading, followed by its raw payoff.
    A reading needs repeated benign episodes. An observed raw loss invalidates
    every reading associated with a changed command in that episode.
    """
    if type(repeats) is not int or repeats < 1 or not 0 <= floor <= 1:
        raise ValueError("provide a positive repeat count and valid raw floor")
    benign, adverse = Counter(), set()
    for changes, value in episodes:
        if not 0 <= value <= 1:
            raise ValueError("protected raw returns must lie in [0, 1]")
        signatures = {(time, action, cue) for time, action, cue in changes if cue is not None}
        if value < floor:
            adverse.update(signatures)
        else:
            benign.update(signatures)
    eligible = defaultdict(set)
    for (time, action, cue), count in benign.items():
        if count >= repeats and (time, action, cue) not in adverse:
            eligible[time, action].add(cue)
    return {key: frozenset(cues) for key, cues in eligible.items()}


@dataclass(frozen=True)
class Context:
    remaining: int
    reference: object
    proposal: object
    evidence: int | None
    checked: bool = False
    withdrawn: bool = False


class DecisionGuard:
    """Follow the current reference once a proposed change leaves its checked scope.

    Each public observation stores the original observation and the evidence
    available before the next command. The reference advances on the executed
    history. Both the initial-check and repeated-check policies can therefore
    be replayed on an independent audit from its recorded public decisions.
    """

    def __init__(self, reference, proposal, horizon, scope, repeated):
        if (type(horizon) is not int or horizon < 1 or type(repeated) is not bool or reference.guards or proposal.guards
                or reference.fallback != proposal.fallback):
            raise ValueError("use fixed deterministic controllers with an agreed retreat and a known horizon")
        self.reference, self.proposal, self.horizon, self.repeated = reference, proposal, horizon, repeated
        self.scope = {command: frozenset(values) for command, values in scope.items()}
        self.fallback, self.guards, self.table, self.representation = reference.fallback, {}, {}, self

    def start(self, observation):
        base, evidence = observation
        return Context(self.horizon, self.reference.representation.start(base),
                       self.proposal.representation.start(base), evidence)

    def choice(self, context):
        reference = self.reference.action(context.reference, context.remaining)
        if context.withdrawn:
            return reference, context.checked, True
        proposal = self.proposal.action(context.proposal, context.remaining)
        if proposal == reference or (context.checked and not self.repeated):
            return proposal, context.checked, False
        permitted = context.evidence in self.scope.get((context.remaining, proposal), ())
        return (proposal, True, False) if permitted else (reference, context.checked, True)

    def action(self, context, remaining, abort=False):
        if remaining != context.remaining:
            raise ValueError("decision evidence needs the same horizon on the public history")
        return self.fallback if abort else self.choice(context)[0]

    def advance(self, context, action, observation):
        base, evidence = observation
        _, checked, withdrawn = self.choice(context)
        return Context(context.remaining - 1, self.reference.representation.advance(context.reference, action, base),
                       self.proposal.representation.advance(context.proposal, action, base), evidence, checked, withdrawn)

    def withdrawal(self, trial):
        """Locate the first withheld command and count changes already executed."""
        context = self.start(trial.observation)
        changed = 0
        for remaining, action, result in trial.trace:
            reference = self.reference.action(context.reference, remaining)
            context = self.advance(context, action, result.observation)
            if context.withdrawn:
                return remaining, changed
            changed += action != reference
        return None
