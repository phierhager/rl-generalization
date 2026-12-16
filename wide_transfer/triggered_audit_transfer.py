"""Compare full and first-disagreement evidence for the same learned proposal."""

from dataclasses import dataclass
from itertools import product
from random import Random
from statistics import mean

from online_split_audit import lower_mean
from wide_transfer.core import episode
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.exploration_gate_development import permits_exploration
from wide_transfer.fixed_disagreement_audit import record, triggered
from wide_transfer.offline_displacement import select_triggered
from wide_transfer.stochastic_effects import lower_event
from wide_transfer.study import upper_binomial
from wide_transfer.transport_learner import CheckedTrials


ARMS = ("full_returns", "first_disagreement")
PHASES = ("sampled", "final")
FIT_BUDGET = 4096
BANK_LIMIT = 12
CLOCK = (128, 384)
ASSESSMENT_RESETS = 32
MIN_GAIN = .02
RISK = .05
ALPHA = .05


@dataclass(eq=False)
class Context:
    reference: object
    age: int


class History:
    def __init__(self, reference):
        self.reference = reference.representation

    def start(self, observation):
        return Context(self.reference.start(observation), 0)

    def advance(self, context, action, observation):
        return Context(self.reference.advance(context.reference, action, observation), context.age + 1)


class TimedChange:
    def __init__(self, reference, start, width, command):
        if reference.guards:
            raise ValueError("the controlled study requires a deterministic public reference with an explicit retreat")
        self.reference, self.start, self.end, self.command = reference, start, start + width, command
        self.fallback = reference.fallback
        self.representation = History(reference)
        self.guards, self.table = {}, {}

    def action(self, context, remaining, abort=False):
        if abort:
            return self.fallback
        if self.start <= context.age < self.end:
            return self.command
        return self.reference.action(context.reference, remaining)


def offer(reference, template):
    return DeadlineController(TimedChange(reference, *template))


def generate_bank(interface, seed):
    horizon = interface.horizon - 1
    timings = ((0, 1), (horizon // 4, 1), (horizon // 2, 1), (horizon // 4, max(2, horizon // 8)))
    actions = sorted((set(interface.protected) & set(interface.deployment)) - {interface.fallback})
    templates = [(start, width, action) for (start, width), action in product(timings, actions) if start + width <= horizon]
    templates = list(dict.fromkeys(templates))
    return Random(f"timed-bank:{seed}").sample(templates, min(BANK_LIMIT, len(templates)))


def scout(environment, reference, seed, score):
    """Select one proposal before independent randomized auditing begins."""
    interface = environment.interface
    end, cap = environment.spent + FIT_BUDGET, interface.horizon + 1
    world = CheckedTrials(environment)
    candidates = {template: offer(reference, template) for template in generate_bank(interface, seed)}
    values = {template: [] for template in candidates}
    while values and world.spent + cap <= end:
        choice = min(values, key=lambda template: len(values[template]))
        trial = episode(world, end, candidates[choice])
        values[choice].append(score(trial))
    measured = {template: mean(returns) for template, returns in values.items() if returns}
    return max(measured, key=measured.get, default=None)


def full_return_gate(records, floor, tail):
    candidate = [sample for sample in records if sample.candidate]
    reference = [sample.value for sample in records if not sample.candidate]
    if not candidate or not reference:
        return dict(approved=False, lower_gain=-1., harm_upper=1., conditional_harm_upper=1., displacement_lower=0.)
    values = [sample.value for sample in candidate]
    lower_gain = lower_mean(values, tail) + lower_mean([1 - payout for payout in reference], tail) - 1.
    risk = upper_binomial(sum(sample.value < floor for sample in candidate), len(candidate), tail)
    joint = upper_binomial(sum(sample.disagreement and sample.value < floor for sample in candidate), len(candidate), tail)
    lower = lower_event(sum(sample.disagreement for sample in records), len(records), tail)
    conditional = min(1., joint / lower) if lower else 1.
    return dict(approved=lower_gain >= MIN_GAIN and max(risk, conditional) <= RISK, lower_gain=lower_gain,
                harm_upper=risk, conditional_harm_upper=conditional, displacement_lower=lower)


def first_disagreement_gate(records, floor):
    selection = select_triggered({"proposal": triggered(records)}, reference_harm_upper=0., harm_below=floor,
                                 gain_target=MIN_GAIN, risk_limit=RISK, alpha=ALPHA / (len(PHASES) * len(ARMS)))
    bounds = selection.bounds[1]
    conditional = min(1., bounds.episode_harm_upper / bounds.disagreement_lower) if bounds.disagreement_lower else 1.
    return dict(approved=selection.certified, lower_gain=bounds.gain_lower, harm_upper=bounds.episode_harm_upper,
                conditional_harm_upper=conditional, displacement_lower=bounds.disagreement_lower)


def certify(records, floor, sampled):
    if len(records) != CLOCK[1] or not CLOCK[0] <= sampled < CLOCK[1]:
        raise ValueError("the audit requires both precommitted sample sizes")
    tail = ALPHA / (5 * len(PHASES) * len(ARMS))
    results = {}
    for name, count in zip(PHASES, (sampled, len(records)), strict=True):
        prefix = records[:count]
        results[name] = dict(time=prefix[-1].finished, disagreement=sum(sample.disagreement for sample in prefix),
                             full_returns=full_return_gate(prefix, floor, tail),
                             first_disagreement=first_disagreement_gate(prefix, floor))
    return results


def fit_and_audit(environment, reference, seed, enforced_floor, scored_return):
    """Run both frozen rules on the same charges and independent audit records."""
    if not permits_exploration(environment.interface, enforced_floor):
        return None, {}, 0
    start = environment.spent
    template = scout(environment, reference, seed, scored_return)
    if template is None:
        return None, {}, environment.spent - start
    audit_start = environment.spent
    limit = audit_start + CLOCK[1] * (environment.interface.horizon + 1)
    records = record(environment, reference, offer(reference, template), CLOCK[1], limit, f"audit:{seed}",
                     enforced_floor, scored_return=scored_return)
    sampled = Random(f"audit-checkpoint:{seed}").randrange(*CLOCK)
    return template, certify(records, environment.interface.fixed_retreat, sampled), environment.spent - start
