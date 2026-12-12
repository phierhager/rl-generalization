"""Allocate a fixed proposal budget across an ordinary survey and protected confirmation."""

from collections import defaultdict
from itertools import product
from statistics import mean

from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.recurrent_option_learning import ANY, GLOBAL_TARGET, SCREEN_RESETS
from wide_transfer.recurrent_option_learning import checked_reset, control, discover, fit, pressures, screen, subset_review
from wide_transfer.trajectory_screen_development import follows
from wide_transfer.transport_learner import CheckedTrials


SURVEY_RESETS = 2


def survey(world, reader, reference, capability, candidates, deadline, floor, score):
    """Measure all global options briefly, then spend confirmation on their observed ordering."""
    horizon = world.interface.horizon
    cap = horizon + 1
    check_cost = cap * len(pressures(capability)) * SCREEN_RESETS
    if reader.spent + SURVEY_RESETS*len(candidates)*cap + check_cost > deadline:
        ranked, status = screen(world, reader, reference, capability, candidates, deadline, floor, score)
        return ranked, status, 0
    controllers = {name: control(reference, horizon, rules, evidence=True) for name, rules in candidates}
    ordinary = capability.catalogue.ordinary
    values, rejected, failures = defaultdict(list), set(), []
    for _, (name, _) in product(range(SURVEY_RESETS), candidates):
        option = controllers[name]
        if name in rejected or any(follows(option, path) for path in failures):
            rejected.add(name)
            continue
        trial, raw, _, verified = checked_reset(world, reader, option, ordinary, floor, score)
        values[name].append(raw)
        if not verified:
            return (), 'mode_mismatch', len(values)
        if raw < floor:
            rejected.add(name)
            failures.append(trial)
    eligible = [(name, rules) for name, rules in candidates if name not in rejected
                and all(not follows(controllers[name], path) for path in failures)]
    nominated = sorted(eligible, key=lambda item: -mean(values[item[0]]))
    ranked, status = screen(world, reader, reference, capability, nominated, deadline, floor, score)
    return ranked, status, len(values)


def surveyed_proposal(world, reference, capability, deadline, seed, floor, score):
    reader = CheckedTrials(EvidenceEpisodes(world, world.read_before_action))
    start = reader.spent
    keys, alternatives = discover(world, reference, capability, deadline, floor, score)
    single = tuple((action,) for action in alternatives)
    pairs = tuple((a, b) for a, b in product(alternatives, repeat=2) if a != b)
    global_bank = [(f'global-{index}', ((ANY, sequence),)) for index, sequence in enumerate((*single, *pairs))]
    stage_end = reader.spent + (deadline-reader.spent)//3
    choices, status, surveyed = survey(world, reader, reference, capability, global_bank, stage_end, floor, score)
    fitted_at = reader.spent
    log = dict(start=start, global_charge=fitted_at-start, feature_count=len(keys), global_positive=len(choices),
               surveyed=surveyed, global_options=len(global_bank))
    if status != 'complete' or choices and choices[0][0] >= GLOBAL_TARGET*(1.-floor):
        return choices, status, dict(log, fit_charge=0, scope_charge=0, rules=0)
    cap = world.interface.horizon + 1
    reserve = len(pressures(capability)) * SCREEN_RESETS * cap * 2
    fitted = fit(world, reference, keys, single, deadline-reserve, seed, floor, score)
    screened_at = reader.spent
    context, status = subset_review(world, reader, reference, capability, fitted, deadline, floor, score)
    return tuple(sorted((*choices, *context), reverse=True)), status, dict(
        log, fit_charge=screened_at-fitted_at, scope_charge=reader.spent-screened_at, rules=len(fitted))
