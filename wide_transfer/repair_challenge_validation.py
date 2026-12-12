"""Test whether a protected challenge exposes a decision-specific failure."""

from dataclasses import asdict
from random import Random

from wide_transfer.challenge_assay import measure
from wide_transfer.compose_decisions_transfer import controller
from wide_transfer.relative_monitor_transfer import checked_return


MAX_PROBES = 4
SEARCH_PAIRS = 8
VALIDATION_PAIRS = 32
ASSAY_ALPHA = .02
VALIDATION_EPISODES = 2 * (MAX_PROBES * SEARCH_PAIRS + VALIDATION_PAIRS)


def probes(evidence):
    """Omit intermediate interventions in fixed controls built from explored commands."""
    supported = sorted(key for key, episodes in evidence.items() if key is not None and episodes)
    ages = sorted({age for age, _ in supported})
    if len(ages) < 3:
        return ()
    commands = sorted({command for _, command in supported})[:MAX_PROBES]
    return tuple(((ages[0], command, ()), (ages[-1], command, ())) for command in commands)


def protected_pairs(world, reference, plan, rng, floor, score, pairs):
    policy = controller(reference, plan)
    raw_loss = ([], [])
    for _ in range(pairs):
        first = rng.getrandbits(1)
        for branch in (first, 1 - first):
            world.environment.set_challenge(bool(branch))
            try:
                _, value = checked_return(world, policy, floor, score, True)
            finally:
                world.environment.set_challenge(False)
            raw_loss[branch].append(value < floor)
    return raw_loss


def calibrate(world, reference, evidence, seed, floor, score):
    """Select a control using protected search, then test its fresh paired outcomes."""
    bank = probes(evidence)
    if not bank:
        return dict(probes=0, control=None, search_effect=None, pairs=0, episodes=0, result=None, supported=False)
    search = Random(f"challenge-control-search:{seed}")
    effects = {}
    for proposal in bank:
        ordinary, challenge = protected_pairs(world, reference, proposal, search, floor, score, SEARCH_PAIRS)
        effects[proposal] = (sum(challenge) - sum(ordinary)) / SEARCH_PAIRS
    control = max(effects, key=effects.get)
    rng = Random(f"challenge-control-confirmation:{seed}")
    ordinary, challenge = protected_pairs(world, reference, control, rng, floor, score, VALIDATION_PAIRS)
    result = measure(ordinary, challenge, ASSAY_ALPHA)
    return dict(probes=len(bank), control=control, search_effect=effects[control], pairs=VALIDATION_PAIRS,
                episodes=2 * (len(bank) * SEARCH_PAIRS + VALIDATION_PAIRS), result=asdict(result),
                supported=result.positive_effect_p <= ASSAY_ALPHA)
