"""Fit a single public feedback decision from randomized common-prefix returns."""

from collections import defaultdict
from dataclasses import dataclass
from random import Random
from statistics import mean

from wide_transfer.core import episode
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.fixed_disagreement_audit import record
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.triggered_audit_transfer import CLOCK, FIT_BUDGET, PHASES, first_disagreement_gate, offer


ARMS = ("fixed_command", "observed_feedback")
COMMANDS_PER_TIME = 4
POOL_COUNT = 4.


@dataclass(frozen=True)
class TrialOutcome:
    value: float
    observations: tuple[int, ...]


@dataclass(frozen=True)
class DecisionContext:
    reference: object
    observation: int
    age: int


class PublicDecision:
    def __init__(self, reference, template):
        if reference.guards:
            raise ValueError("the shared prefix requires a deterministic public reference without guards")
        self.reference = reference
        self.age, self.default, commands = template
        self.commands = dict(commands)
        self.fallback = reference.fallback
        self.guards, self.table, self.representation = {}, {}, self

    def start(self, observation):
        return DecisionContext(self.reference.representation.start(observation), observation, 0)

    def advance(self, context, action, observation):
        reference = self.reference.representation.advance(context.reference, action, observation)
        return DecisionContext(reference, observation, context.age + 1)

    def action(self, context, remaining, abort=False):
        if abort:
            return self.fallback
        if context.age == self.age:
            command = self.commands.get(context.observation, self.default)
            if command is not None:
                return command
        return self.reference.action(context.reference, remaining)


def controller(reference, template):
    return DeadlineController(PublicDecision(reference, template)) if template is not None else reference


def bank(interface, seed):
    horizon = interface.horizon - 1
    slots = (0, horizon // 4, horizon // 2)
    actions = sorted((set(interface.protected) & set(interface.deployment)) - {interface.fallback})
    source = Random(f"observed-decision-bank:{seed}")
    return [(slot, command) for slot in slots for command in source.sample(actions, min(COMMANDS_PER_TIME, len(actions)))]


def scout(environment, reference, seed, score):
    interface = environment.interface
    end, cap = environment.spent + FIT_BUDGET, interface.horizon + 1
    world = CheckedTrials(environment)
    policies = {key: offer(reference, (key[0], 1, key[1])) for key in bank(interface, seed)}
    policies[None] = reference
    evidence = {key: [] for key in policies}
    while world.spent + cap <= end:
        selected = min(evidence, key=lambda key: len(evidence[key]))
        trial = episode(world, end, policies[selected])
        value = score(trial)
        if not 0 <= value <= 1 or (selected is None and value < interface.fixed_retreat):
            raise ValueError("raw scouting returns violated the reference contract")
        observations = (trial.observation, *(outcome.observation for _, _, outcome in trial.trace[:-1]))
        evidence[selected].append(TrialOutcome(value, observations if trial.trace else ()))
    return evidence


def reached(trials, age):
    groups = defaultdict(list)
    for trial in trials:
        if age < len(trial.observations):
            groups[trial.observations[age]].append(trial.value)
    return groups


def choose(evidence):
    options = {key: trials for key, trials in evidence.items() if key is not None and trials}
    if not options:
        return dict.fromkeys(ARMS)
    age, command = max(options, key=lambda key: mean(trial.value for trial in options[key]))
    fixed = (age, command, ())
    reference = reached(evidence[None], age)
    if not reference:
        return dict(zip(ARMS, (fixed, None), strict=True))
    alternatives = {key[1]: reached(trials, age) for key, trials in options.items() if key[0] == age}
    pooled_reference = mean(value for values in reference.values() for value in values)
    global_gain = {action: mean(value for outcomes in groups.values() for value in outcomes) - pooled_reference
                   for action, groups in alternatives.items() if groups}
    rules = []
    for observation, reference_returns in sorted(reference.items()):
        local = {}
        for action, groups in alternatives.items():
            if observation in groups:
                returns = groups[observation]
                count = min(len(returns), len(reference_returns))
                contrast = mean(returns) - mean(reference_returns)
                local[action] = (count * contrast + POOL_COUNT * global_gain[action]) / (count + POOL_COUNT)
        chosen = max(local, key=local.get, default=None)
        if chosen is not None and local[chosen] > 0.:
            rules.append((observation, chosen))
    learned = (age, None, tuple(rules)) if rules else None
    return dict(zip(ARMS, (fixed, learned), strict=True))


def audit(environment, reference, template, seed, enforced_floor, score):
    if template is None:
        return {}
    limit = environment.spent + CLOCK[1] * (environment.interface.horizon + 1)
    log = record(environment, reference, controller(reference, template), CLOCK[1], limit, f"audit:{seed}",
                 enforced_floor, scored_return=score)
    if log is None:
        raise ValueError("the matched audit exceeded its reserved allowance")
    sampled = Random(f"audit-checkpoint:{seed}").randrange(*CLOCK)
    gates = {}
    for phase, count in zip(PHASES, (sampled, CLOCK[1]), strict=True):
        prefix = log[:count]
        gates[phase] = dict(time=prefix[-1].finished, disagreement=sum(item.disagreement for item in prefix),
                            **first_disagreement_gate(prefix, environment.interface.fixed_retreat))
    return gates
