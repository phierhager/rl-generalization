"""Challenge a small bank of repaired compositions before a fresh audit."""

from collections import Counter
from random import Random
from statistics import mean

from wide_transfer.repair_bank import evaluate_rounds


ORDINARY_ROUNDS = 6
CHALLENGE_ROUNDS = 12
EXTRA_EPISODES = 3 * ORDINARY_ROUNDS + 2 * CHALLENGE_ROUNDS


def options(plan):
    """Retain the proposed plan and try its most-used command at every proposed decision."""
    if plan is None:
        return ()
    commands = Counter()
    for _, default, rules in plan:
        if default is None:
            commands.update(action for _, action in rules)
        else:
            commands[default] += 1
    if len(plan) < 2 or not commands:
        return (plan,)
    command, _ = commands.most_common(1)[0]
    repeated = tuple((age, command, ()) for age, _, _ in plan)
    return tuple(dict.fromkeys((plan, repeated)))


def select(world, reference, proposal, seed, floor, score, challenged):
    """Choose from the same candidates and protected episode counts in both arms.

    Rank by the fresh ordinary comparison. The later protected episodes can
    veto a candidate with a raw loss. An externally supported challenge mode
    changes the reset distribution for those episodes. The ordinary payoff
    audit runs independently after this screen.
    """
    bank = options(proposal)
    if not bank:
        return None, dict(candidates=0, viable=0, passed=0, episodes=0, survivors=())
    rng = Random(f"repair-stress:{seed}")
    nominal = evaluate_rounds(world, reference, (None, *bank), rng, floor, score, ORDINARY_ROUNDS)
    target = mean(nominal[None])
    nominal_gain = {plan: mean(nominal[plan]) - target for plan in bank}
    viable = {plan: merit for plan, merit in nominal_gain.items() if merit > 0 and min(nominal[plan]) >= floor}
    tested = {}
    if viable:
        world.environment.set_challenge(challenged)
        try:
            tested = evaluate_rounds(world, reference, tuple(viable), rng, floor, score, CHALLENGE_ROUNDS)
        finally:
            world.environment.set_challenge(False)
    survivors = {plan: viable[plan] for plan, values in tested.items() if min(values) >= floor}
    observed = (len(bank) + 1) * ORDINARY_ROUNDS + len(tested) * CHALLENGE_ROUNDS
    chosen = max(survivors, key=survivors.get, default=None)
    return chosen, dict(candidates=len(bank), viable=len(viable), passed=len(survivors), episodes=observed,
                        survivors=tuple(survivors))
