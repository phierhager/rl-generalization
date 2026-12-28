"""Select a new proposal with fresh protected returns after a loss of gain."""

from random import Random
from statistics import mean

from wide_transfer.compose_decisions_transfer import controller
from wide_transfer.monitored_composition_transfer import TOTAL
from wide_transfer.relative_monitor_transfer import checked_return
from wide_transfer.triggered_audit_transfer import CLOCK


MAX_PROPOSALS = 14
SCREEN_ROUNDS = 4
FINAL_ROUNDS = 6
MAX_SCREEN = (MAX_PROPOSALS + 1) * SCREEN_ROUNDS + 2 * FINAL_ROUNDS


def retained_candidates(evidence, previous, single):
    """Keep previously explored commands, the fitted single, and one prior subset."""
    recorded = [((age, command, ()),) for age, command in sorted(key for key in evidence if key is not None and evidence[key])]
    subset = previous[:-1] if len(previous) > 2 else ()
    return tuple(dict.fromkeys(plan for plan in (single, *recorded, subset) if plan))[:MAX_PROPOSALS]


def evaluate_rounds(world, reference, options, rng, floor, score, rounds):
    observations = {option: [] for option in options}
    policies = {option: controller(reference, option) for option in options}
    for _ in range(rounds):
        order = list(options)
        rng.shuffle(order)
        for option in order:
            _, value = checked_return(world, policies[option], floor, score, option is not None)
            observations[option].append(value)
    return observations


def select(world, reference, evidence, previous, single, seed, floor, score):
    cap = world.interface.horizon + 1
    if world.spent + CLOCK[1] * cap > TOTAL:
        return single, dict(episodes=0, proposals=0, viable=0, composite=False, stage_two=False)
    bank = retained_candidates(evidence, previous, single)
    rng = Random(f"repair-bank:{seed}")
    observed = evaluate_rounds(world, reference, (None, *bank), rng, floor, score, SCREEN_ROUNDS)
    threshold = mean(observed[None])
    safe = {plan: mean(values) for plan, values in observed.items() if plan is not None and min(values) >= floor}
    viable = {plan: value for plan, value in safe.items() if value > threshold}
    best = max(viable, key=viable.get, default=None)
    episodes = (len(bank) + 1) * SCREEN_ROUNDS
    per_slot = {}
    for plan in sorted(safe, key=safe.get, reverse=True):
        if len(plan) == 1:
            per_slot.setdefault(plan[0][0], plan[0])
    proposed = tuple(sorted(per_slot.values()))
    run_composite = len(proposed) > 1 and proposed != best
    if run_composite:
        tested = evaluate_rounds(world, reference, (best, proposed), rng, floor, score, FINAL_ROUNDS)
        episodes += 2 * FINAL_ROUNDS
        qualified = {plan: mean(values) for plan, values in tested.items() if plan is not None and min(values) >= floor
                     and mean(values) > threshold}
        best = max(qualified, key=qualified.get, default=None)
    return best, dict(episodes=episodes, proposals=len(bank), viable=len(viable), stage_two=run_composite,
                      composite=run_composite and best == proposed)
