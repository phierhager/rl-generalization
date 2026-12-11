"""Screen complete repairs and verify the challenge in the directions they use."""

from collections import Counter
from dataclasses import asdict
from random import Random
from statistics import mean

from wide_transfer.challenge_assay import measure
from wide_transfer.repair_bank import evaluate_rounds
from wide_transfer.repair_challenge_validation import ASSAY_ALPHA, calibrate, probes, protected_pairs
from wide_transfer.repair_stress import CHALLENGE_ROUNDS, ORDINARY_ROUNDS, options


ARMS = ('global_control', 'completed_repair', 'relevant_control')
SECONDARY_PAIRS = 24
MAX_BANK = 3
SCREEN_EPISODES = (MAX_BANK + 1) * ORDINARY_ROUNDS + MAX_BANK * CHALLENGE_ROUNDS
EXTRA_EPISODES = 2 * SECONDARY_PAIRS + SCREEN_EPISODES


def complete(primary, bank, available):
    """Copy a tested interior command while preserving both feedback rules around it."""
    if len(bank) != 2:
        return None
    command = bank[1][0][1]
    parts = {age: (default, rules) for age, default, rules in primary}
    first, last = min(parts), max(parts)
    for age, action in available:
        default, rules = parts.get(age, (None, ()))
        if first < age < last and action == command and not rules and action != default:
            parts[age] = action, ()
            return tuple((time, *decision) for time, decision in sorted(parts.items()))
    return None


def repeated_commands(plan, available):
    """Find explicit commands that can recur at the two scouted endpoints."""
    ages = {age for age, _ in available}
    if plan is None or len(ages) < 3:
        return ()
    stages = {age: {default, *(action for _, action in rules)} for age, default, rules in plan}
    return tuple(sorted((stages.get(min(ages), set()) & stages.get(max(ages), set())) - {None}))


def secondary_control(plans, available, controls, primary_control):
    counts = Counter(action for plan in plans for action in repeated_commands(plan, available))
    eligible = (control for control in controls if control != primary_control and counts[control[0][1]])
    return max(eligible, key=lambda control: counts[control[0][1]], default=None)


def decide(metadata, arm, floor):
    """Apply each registered rule to the very same selection evidence."""
    if arm not in ARMS:
        raise ValueError('use a registered challenge comparison arm')
    global_assay = metadata['global_assay']
    if global_assay is None or not global_assay['supported']:
        return None
    supported = {global_assay['control'][0][1]}
    secondary = metadata['secondary']
    if secondary is not None and secondary['result']['positive_effect_p'] <= ASSAY_ALPHA:
        supported.add(secondary['control'][0][1])
    values = metadata['bank'][:metadata['base_options']] if arm == ARMS[0] else metadata['bank']
    eligible = [entry for entry in values if entry['challenge_min'] is not None and entry['challenge_min'] >= floor
                and (arm != ARMS[2] or set(repeated_commands(entry['plan'], metadata['available'])) <= supported)]
    best = max(eligible, key=lambda entry: entry['mean'], default=None)
    return best['plan'] if best is not None else None


def collect(world, reference, primary, evidence, seed, floor, score):
    """Collect common protected trials for all three release rules."""
    base = options(primary)
    if not base:
        return dict(base_options=0, available=(), controls=(), global_assay=None, secondary=None,
                    bank=(), reference_mean=None, episodes=0)
    available = tuple(sorted(key for key in evidence if key is not None and evidence[key]))
    extra = complete(primary, base, available)
    bank = base if extra is None or extra in base else (*base, extra)
    controls = probes(evidence)
    global_assay = calibrate(world, reference, evidence, seed, floor, score)
    control = secondary_control(bank, available, controls, global_assay['control'])
    secondary = None
    if control is not None:
        ordinary, challenged = protected_pairs(world, reference, control, Random(f'relevant-confirmation:{seed}'),
                                              floor, score, SECONDARY_PAIRS)
        secondary = dict(control=control, result=asdict(measure(ordinary, challenged, ASSAY_ALPHA)))
    rng = Random(f'complete-repair-screen:{seed}')
    nominal = evaluate_rounds(world, reference, (None, *bank), rng, floor, score, ORDINARY_ROUNDS)
    target = mean(nominal[None])
    viable = tuple(plan for plan in bank if min(nominal[plan]) >= floor and mean(nominal[plan]) > target)
    comparison = {}
    if viable:
        world.environment.set_challenge(True)
        try:
            comparison = evaluate_rounds(world, reference, viable, rng, floor, score, CHALLENGE_ROUNDS)
        finally:
            world.environment.set_challenge(False)
    tested = tuple(dict(plan=plan, mean=mean(nominal[plan]), minimum=min(nominal[plan]),
                        challenge_min=min(comparison[plan]) if plan in comparison else None) for plan in bank)
    return dict(base_options=len(base), available=available, controls=controls, global_assay=global_assay,
                secondary=secondary, bank=tested, reference_mean=target,
                episodes=(len(bank) + 1) * ORDINARY_ROUNDS + len(viable) * CHALLENGE_ROUNDS)
