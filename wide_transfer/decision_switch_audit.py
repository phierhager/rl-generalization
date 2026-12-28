"""Test policy improvement using outcomes after the first changed decision."""

from dataclasses import dataclass
from math import log
from random import Random

from online_study.learning import PairedAudit, signature
from wide_transfer.core import episode


def changed_decision(trial, alternative):
    """Replay the shared prefix until the alternative would request a different command."""
    context = alternative.representation.start(trial.observation)
    abort = False
    for remaining, action, outcome in trial.trace:
        if alternative.action(context, remaining, abort) != action:
            return True
        guard = alternative.guards.get((context, action))
        abort = abort or (guard is not None and guard != signature(outcome))
        context = alternative.representation.advance(context, action, outcome.observation)
    return False


@dataclass(frozen=True)
class SwitchEvidence:
    episodes: int
    disagreements: int
    full_time: int | None
    disagreement_time: int | None
    paid_losses: int


def compare(world, previous, candidate, limit, seed, *, attempt=1, stop_on_disagreement=False):
    """Use the same fixed-policy randomized trials for both sequential tests.

    The comparison assumes a stable law, independent resets, and deterministic
    episode controllers. The independent coin can be drawn before reset because
    its branch has no effect on observations until the controllers disagree.
    """
    interface = world.interface
    floor = interface.fixed_retreat
    if not interface.can_preserve_retreat or floor >= 1:
        raise ValueError("the switch audit requires an enforced payout floor below one")
    cap, start = interface.horizon + 1, world.spent
    rng = Random(seed)
    policies = previous, candidate
    full, disagreement = PairedAudit(attempt), PairedAudit(attempt)
    full_time = disagreement_time = None
    episodes = disagreements = losses = 0
    while world.spent + cap <= limit:
        index = rng.getrandbits(1)
        trial = episode(world, limit, policies[index])
        differs = changed_decision(trial, policies[1 - index])
        episodes += 1
        disagreements += differs
        if trial.returned < floor:
            losses += 1
            break
        excess = (trial.returned - floor) / (1 - floor)
        marks = (excess, 0.0) if index else (0.0, excess)
        full.add(*marks)
        if differs:
            disagreement.add(*marks)
        elapsed = world.spent - start
        if full_time is None and full.log_evidence(0.0) > -log(full.alpha):
            full_time = elapsed
        if differs and disagreement_time is None and disagreement.log_evidence(0.0) > -log(disagreement.alpha):
            disagreement_time = elapsed
            if stop_on_disagreement:
                break
    if losses:
        full_time = disagreement_time = None
    return SwitchEvidence(episodes, disagreements, full_time, disagreement_time, losses)
