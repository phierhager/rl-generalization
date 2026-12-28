"""Test whether retaining the prior command identifies delayed transition effects."""

from collections import Counter, defaultdict
from math import log

from wide_transfer import terminal_evidence_planning as base


LAG_MARGIN, HORIZON = .05, 12


def events(evidence, lag):
    for readings, commands, _ in evidence:
        for step in range(1, len(commands)):
            yield readings[step], commands[step - lag], readings[step + 1]


def transition_counts(evidence, lag):
    effects, pooled, destinations = defaultdict(Counter), defaultdict(Counter), Counter()
    for reading, command, successor in events(evidence, lag):
        effects[reading, command][successor] += 1
        pooled[reading][successor] += 1
        destinations[successor] += 1
    return effects, pooled, destinations


def cross_score(fit, check, lag):
    effects, pooled, destinations = transition_counts(fit, lag)
    size = destinations.total()
    score, records = 0., 0
    for reading, command, successor in events(check, lag):
        transitions = effects[reading, command]
        contexts = pooled[reading]
        prior = (destinations[successor] + 1.) / (size + len(destinations) + 1)
        local = (contexts[successor] + base.TRANSITION_PRIOR * prior) / (contexts.total() + base.TRANSITION_PRIOR)
        probability = (transitions[successor] + base.TRANSITION_PRIOR * local) / (
            transitions.total() + base.TRANSITION_PRIOR)
        score += log(probability)
        records += 1
    return score / records


def lag_test(evidence):
    folds = (evidence[::2], evidence[1::2])
    differences = tuple(cross_score(fit, check, 1) - cross_score(fit, check, 0)
                        for fit, check in (folds, folds[::-1]))
    return min(differences) >= LAG_MARGIN, differences


def planning_edges(evidence, commands, lag):
    effects, pooled, _ = transition_counts(evidence, lag)
    edges = {}
    for (reading, command), counts in sorted(effects.items()):
        if command not in commands or counts.total() < base.MIN_ACTION_SAMPLES:
            continue
        prior = pooled[reading]
        prior_scale = base.TRANSITION_PRIOR / prior.total()
        total = counts.total() + base.TRANSITION_PRIOR
        weights = tuple((dest, (counts[dest] + mass * prior_scale) / total) for dest, mass in sorted(prior.items()))
        edges[reading, command] = weights
    return edges


def lagged_plan(evidence, commands, reward):
    edges = planning_edges(evidence, commands, 1)
    states = {(reading, command) for reading, command in edges}
    by_reading = defaultdict(set)
    for reading, command in states:
        by_reading[reading].add(command)
    values, policy = {}, {}
    for _ in range(HORIZON):
        updated = {}
        for context, weights in edges.items():
            if len(by_reading[context[0]]) < 2:
                continue
            options = [(sum(prob * (reward.get(dest, 0.) + base.DISCOUNT * values.get((dest, command), 0.))
                            for dest, prob in weights), command) for command in commands]
            value, command = max(options, key=lambda choice: (choice[0], -choice[1]))
            updated[context] = value
            policy[context] = command
        values = updated
    return tuple(sorted((context, command) for context, command in policy.items() if abs(values[context]) > 1e-12))


class Feedback:
    guards = {}

    def __init__(self, reference, decisions, evidence, previous):
        self.reference, self.representation = reference, self
        self.fallback, self.evidence = reference.fallback, evidence
        self.table = dict(decisions)
        self.previous = previous

    def start(self, observation):
        token = observation[0] if self.evidence else observation
        return token, None, self.reference.representation.start(token)

    def advance(self, context, action, observation):
        token = observation[0] if self.evidence else observation
        return token, action, self.reference.representation.advance(context[2], action, token)

    def action(self, context, remaining, abort=False):
        if abort:
            return self.fallback
        token, last, state = context
        key = (token, last) if self.previous else token
        return self.table[key] if key in self.table else self.reference.action(state, remaining)
