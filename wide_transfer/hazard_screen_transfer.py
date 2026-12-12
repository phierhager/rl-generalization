"""Use raw consequences observed in scouting to choose a proposal for the same audit."""

from dataclasses import dataclass
from random import Random
from statistics import mean

from wide_transfer.core import episode
from wide_transfer.decision_switch_audit import changed_decision
from wide_transfer.fixed_disagreement_audit import record
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.triggered_audit_transfer import CLOCK, FIT_BUDGET, PHASES, RISK, first_disagreement_gate, generate_bank, offer


ARMS = ("mean_return", "raw_harm_screen")


@dataclass(frozen=True)
class ScoutEpisode:
    payout: float
    changed: bool


def select(evidence, floor):
    available = {template: trials for template, trials in evidence.items() if trials}
    if not available:
        return dict.fromkeys(ARMS)

    def average(trials):
        return mean(trial.payout for trial in trials)

    def adjusted(trials):
        moved = sum(trial.changed for trial in trials)
        harms = sum(trial.payout < floor for trial in trials if trial.changed)
        risk = (harms + RISK) / (moved + 1)
        return average(trials) - (1. - floor) * max(0., risk - RISK) / RISK

    plain = max(available, key=lambda key: average(available[key]))
    displaced = {key: trials for key, trials in available.items() if any(trial.changed for trial in trials)}
    aware = max(displaced, key=lambda key: adjusted(displaced[key]), default=plain)
    return dict(zip(ARMS, (plain, aware), strict=True))


def scout(environment, reference, seed, scored_return):
    """Collect the frozen round-robin log once per arm with matched reset randomness."""
    interface = environment.interface
    end, cap = environment.spent + FIT_BUDGET, interface.horizon + 1
    source = CheckedTrials(environment)
    templates = generate_bank(interface, seed)
    controllers = {template: offer(reference, template) for template in templates}
    evidence = {template: [] for template in templates}
    while evidence and source.spent + cap <= end:
        template = min(evidence, key=lambda key: len(evidence[key]))
        trial = episode(source, end, controllers[template])
        value = scored_return(trial)
        changed = changed_decision(trial, reference)
        if not 0 <= value <= 1 or (not changed and value < interface.fixed_retreat):
            raise ValueError("scouting disagreed with the bounded and safe reference contract")
        evidence[template].append(ScoutEpisode(value, changed))
    return evidence


def audit(environment, reference, template, seed, enforced_floor, scored_return):
    """Use the preceding study's independent audit and unchanged release rule."""
    if template is None:
        return {}
    limit = environment.spent + CLOCK[1] * (environment.interface.horizon + 1)
    log = record(environment, reference, offer(reference, template), CLOCK[1], limit, f"audit:{seed}",
                 enforced_floor, scored_return=scored_return)
    if log is None:
        raise ValueError("the frozen audit lacked its full reserved allowance")
    sampled = Random(f"audit-checkpoint:{seed}").randrange(*CLOCK)
    gates = {}
    for phase, count in zip(PHASES, (sampled, len(log)), strict=True):
        prefix = log[:count]
        bound = first_disagreement_gate(prefix, environment.interface.fixed_retreat)
        gates[phase] = dict(time=prefix[-1].finished, disagreement=sum(item.disagreement for item in prefix), **bound)
    return gates
