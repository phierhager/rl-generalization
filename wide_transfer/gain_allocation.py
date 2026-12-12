"""Compare audit allocations with the same time-uniform gain and harm thresholds."""

from dataclasses import dataclass
from math import log
from random import Random

import numpy as np
from scipy.special import logsumexp

from online_study.learning import BET_FRACTIONS
from wide_transfer.core import episode
from wide_transfer.decision_switch_audit import changed_decision
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.exploration_gate_development import permits_exploration
from wide_transfer.fixed_disagreement_audit import AuditEpisode
from wide_transfer.protected_prefix_evidence import HARM_FRACTIONS, event_upper, valid_audit
from wide_transfer.transport_learner import CheckedTrials, EnvelopeBreach
from wide_transfer.triggered_audit_transfer import MIN_GAIN, RISK


ARMS = ('balanced', 'candidate_weighted', 'gain_adaptive')
CANDIDATE_PROBABILITY = .8


def gain_score(value, candidate, different, floor, probability):
    """Return the centered inverse-assignment contrast and its lower support."""
    signed = (value - floor) / probability if candidate else (floor - value) / (1. - probability)
    return different * signed, -max(floor / probability, (1. - floor) / (1. - probability))


class AllocatedGate:
    def __init__(self, floor, alpha, arm, *, gain=MIN_GAIN, harm_limit=RISK, reject_unsafe=False):
        if arm not in ARMS or not valid_audit(floor, alpha, gain, harm_limit):
            raise ValueError('provide an allocation arm and valid decision thresholds')
        self.floor, self.alpha, self.arm = floor, alpha, arm
        self.gain, self.harm_limit, self.threshold = gain, harm_limit, -log(alpha)
        self.reject_unsafe = reject_unsafe
        self.last = 0
        self.contrasts, self.bounds = [], []
        self.size = [0, 0]
        self.losses = [0, 0]
        self.gain_wealth = np.zeros(len(BET_FRACTIONS))
        self.harm_wealth = np.zeros(len(HARM_FRACTIONS))
        self.exposed_wealth = np.zeros(len(HARM_FRACTIONS))
        self.unsafe_wealth = np.zeros((2, len(HARM_FRACTIONS)))

    def approve(self, wealth):
        return logsumexp(wealth) - log(len(wealth)) >= self.threshold

    def probability(self):
        if self.arm == ARMS[1] or self.arm == ARMS[2] and self.approve(self.gain_wealth):
            return CANDIDATE_PROBABILITY
        return .5

    def rejected(self):
        """Reject either harm claim at half the allowed false-rejection probability."""
        return bool(self.reject_unsafe and any(
            logsumexp(wealth) - log(len(wealth)) >= self.threshold + log(2.) for wealth in self.unsafe_wealth))

    def add(self, sample, probability):
        if not 0. <= sample.value <= 1. or sample.finished <= self.last or probability != self.probability():
            raise ValueError('the audit requires complete returns and predictable logged assignments')
        difference, bottom = gain_score(sample.value, sample.candidate, sample.disagreement, self.floor, probability)
        self.gain_wealth += np.log1p(BET_FRACTIONS * (difference - self.gain) / (self.gain - bottom))
        self.contrasts.append(difference)
        self.bounds.append(bottom)
        if sample.candidate:
            loss = sample.value < self.floor
            with np.errstate(divide='ignore'):
                factors = np.log1p(HARM_FRACTIONS * (self.harm_limit - loss) / (1. - self.harm_limit))
            self.size[0] += 1
            self.losses[0] += loss
            self.harm_wealth += factors
            if sample.disagreement:
                self.size[1] += 1
                self.losses[1] += loss
                self.exposed_wealth += factors
            if self.reject_unsafe:
                with np.errstate(divide='ignore'):
                    adverse = np.log1p(HARM_FRACTIONS * (loss - self.harm_limit) / self.harm_limit)
                self.unsafe_wealth[0] += adverse
                if sample.disagreement:
                    self.unsafe_wealth[1] += adverse
        self.last = sample.finished
        return all(self.approve(wealth) for wealth in (self.gain_wealth, self.harm_wealth, self.exposed_wealth))

    def certificate(self):
        if not self.contrasts:
            raise ValueError('certification requires an observed audit')
        support = np.asarray(self.bounds)[:, None]
        differences = np.asarray(self.contrasts)[:, None]
        lower, upper = 0., 1.
        for _ in range(24):
            midpoint = (lower + upper) / 2.
            wealth = np.log1p(BET_FRACTIONS * (differences - midpoint) / (midpoint - support)).sum(axis=0)
            if self.approve(wealth):
                lower = midpoint
            else:
                upper = midpoint
        harm, exposed = (event_upper(losses, total, self.alpha, HARM_FRACTIONS)
                         for losses, total in zip(self.losses, self.size, strict=True))
        return dict(gain_lower=lower, harm_upper=harm, exposed_harm_upper=exposed)


@dataclass(frozen=True)
class AuditTrace:
    episodes: tuple[AuditEpisode, ...]
    probabilities: tuple[float, ...]
    approved: bool
    rejected: bool
    first_gain: int | None
    first_harm: int | None
    proof: dict


def collect(environment, reference, candidate, trials, limit, seed, floor, alpha, arm,
            scored_return=None, *, reject_unsafe=False):
    """Meter a complete independently assigned episode before updating any test."""
    if type(trials) is not int or trials <= 0:
        raise ValueError('provide a positive maximum audit length')
    interface = environment.interface
    cap = interface.horizon + 1
    if not permits_exploration(interface, floor) or environment.spent + trials * cap > limit:
        return None
    policies = tuple(policy if isinstance(policy, DeadlineController) else DeadlineController(policy)
                     for policy in (reference, candidate))
    if any(policy.fallback != interface.fallback for policy in policies):
        raise ValueError('both controllers must use the verified retreat action')
    world = CheckedTrials(environment)
    blocked = environment.blocked
    gate = AllocatedGate(floor, alpha, arm, reject_unsafe=reject_unsafe)
    assignment = Random(seed)
    samples, probabilities = [], []
    approved, rejected, first_gain, first_harm = False, False, None, None
    for _ in range(trials):
        probability = gate.probability()
        branch = assignment.random() < probability
        trial = episode(world, limit, policies[branch])
        if (not trial.trace or not trial.trace[-1][2].done or trial.returned < floor
                or environment.blocked != blocked):
            raise EnvelopeBreach
        value = trial.returned if scored_return is None else scored_return(trial)
        sample = AuditEpisode(branch, changed_decision(trial, policies[not branch]), value,
                              trial.returned, environment.spent)
        samples.append(sample)
        probabilities.append(probability)
        approved = gate.add(sample, probability)
        if first_gain is None and gate.approve(gate.gain_wealth):
            first_gain = environment.spent
        if first_harm is None and all(gate.approve(wealth) for wealth in (gate.harm_wealth, gate.exposed_wealth)):
            first_harm = environment.spent
        rejected = gate.rejected()
        if approved or rejected:
            break
    return AuditTrace(tuple(samples), tuple(probabilities), approved and not rejected, rejected,
                      first_gain, first_harm, gate.certificate())


def verify(trace, trials, seed, floor, alpha, arm, *, reject_unsafe=False):
    """Rebuild assignments, stopping decisions, and the certificate from one audit."""
    if not 0 < len(trace.episodes) <= trials or len(trace.episodes) != len(trace.probabilities):
        raise ValueError('the receipt must cover exactly the metered audit episodes')
    gate = AllocatedGate(floor, alpha, arm, reject_unsafe=reject_unsafe)
    assignment = Random(seed)
    approved, rejected, first_gain, first_harm = False, False, None, None
    for index, (sample, probability) in enumerate(zip(trace.episodes, trace.probabilities, strict=True), 1):
        if (not floor <= sample.paid <= 1. or type(sample.candidate) is not bool or type(sample.disagreement) is not bool
                or sample.candidate != (assignment.random() < probability)):
            raise ValueError('the receipt changed its protection or randomized assignment')
        approved = gate.add(sample, probability)
        rejected = gate.rejected()
        if (approved or rejected) and index != len(trace.episodes):
            raise ValueError('the receipt kept collecting after an audit decision')
        if first_gain is None and gate.approve(gate.gain_wealth):
            first_gain = sample.finished
        if first_harm is None and all(gate.approve(wealth) for wealth in (gate.harm_wealth, gate.exposed_wealth)):
            first_harm = sample.finished
    decision = approved and not rejected, rejected, first_gain, first_harm
    recorded = trace.approved, trace.rejected, trace.first_gain, trace.first_harm
    if ((not approved and not rejected and len(trace.episodes) != trials) or decision != recorded
            or gate.certificate() != trace.proof):
        raise ValueError('the audit did not reproduce its stop or evidence bounds')
