"""Estimate randomized policy-edit effects on the trajectories that reach each edit."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import sha256
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.recurrent_global_screen import survey, surveyed_proposal
from wide_transfer.recurrent_global_screen_development import FIT_BUDGET, PANELS
from wide_transfer.recurrent_option_development import case as assess
from wide_transfer.recurrent_option_learning import ANY, GLOBAL_TARGET, SCREEN_RESETS
from wide_transfer.recurrent_option_learning import checked_reset, control, discover, pressures, screen
from wide_transfer.transport_learner import CheckedTrials


DRAWS = range(1843200, 1843208)
ARMS = 'isolated_edits', 'all_assignments', 'reached_assignments'
MAX_RESETS, MIN_REPEATS, MIN_EFFECT = 144, 4, .008
RULE_LIMITS = 16, 6


def readings(trial):
    """List the readings available when a contextual command could first be issued."""
    seen = set()
    observation = trial.observation
    for remaining, _command, result in trial.trace:
        if remaining > 1:
            seen.add(observation[0])
        observation = result.observation
    return seen


def fitting_trials(world, checked, reference, capability, contexts, choices, base, deadline, seed, floor, score,
                   *, record_history=None):
    horizon = world.interface.horizon
    maximum = min(MAX_RESETS, (deadline-checked.spent)//(horizon+1))
    if not contexts or len(choices) < 2 or maximum < 2*MIN_REPEATS*len(choices):
        return
    seed = Random(f'reached-factorial:{seed}')
    ordinary = capability.catalogue.ordinary
    for index in range(maximum):
        assigned = tuple(seed.choice(choices) for _ in contexts)
        commands = tuple((key, action) for key, action in zip(contexts, assigned, strict=True) if action)
        policy = control(reference, horizon, (*commands, *base), evidence=True)
        trial, payoff, _, valid = checked_reset(world, checked, policy, ordinary, floor, score)
        if record_history is not None:
            record_history(trial)
        yield index % 2, assigned, payoff, tuple(sorted(readings(trial))), valid
        if not valid:
            break


def estimate(contexts, choices, evidence, *, condition_on_reach):
    values = defaultdict(list)
    for fold, assigned, score, observed, _ in evidence:
        seen = set(observed)
        for key, action in zip(contexts, assigned, strict=True):
            if not condition_on_reach or key[1] in seen:
                values[key, action, fold].append(score)

    results = []
    for key in contexts:
        benchmark = [values[key, (), fold] for fold in (0, 1)]
        if min(map(len, benchmark)) < MIN_REPEATS:
            continue
        strongest = None
        for commands in choices[1:]:
            measured = [values[key, commands, fold] for fold in (0, 1)]
            if min(map(len, measured)) < MIN_REPEATS:
                continue
            margin = min(mean(arm)-mean(base) for arm, base in zip(measured, benchmark, strict=True))
            if margin >= MIN_EFFECT and (strongest is None or (margin, commands) > strongest):
                strongest = margin, commands
        if strongest is not None:
            results.append((strongest[0], key, strongest[1]))
    return tuple((key, commands) for _, key, commands in sorted(results, reverse=True))


def fit(world, reference, capability, deadline, seed, floor, score, *, condition_on_reach, history_estimator=None,
        retained=()):
    checked = CheckedTrials(EvidenceEpisodes(world, world.read_before_action))
    start = checked.spent
    keys, actions = discover(world, reference, capability, deadline, floor, score)
    singles = tuple((action,) for action in actions)
    alternations = tuple((a, b) for a, b in product(actions, repeat=2) if a != b)
    portfolio = [(f'global-{index}', ((ANY, sequence),)) for index, sequence in enumerate((*singles, *alternations))]
    familiar = {rules for _, rules in portfolio}
    portfolio.extend((name, rules) for name, rules in retained if rules not in familiar)
    end_global = checked.spent + (deadline-checked.spent)//3
    primary, status, surveyed = survey(world, checked, reference, capability, portfolio, end_global, floor, score)
    before = checked.spent
    log = dict(start=start, global_charge=before-start, feature_count=len(keys), global_positive=len(primary),
               global_options=len(portfolio), surveyed=surveyed, randomized_trials=0, randomized_digest=None)
    if retained:
        log['retained_candidates'] = sum(name.startswith('rebound-') for name, _ in portfolio)
    if status != 'complete' or primary and primary[0][0] >= GLOBAL_TARGET*(1.-floor):
        if retained:
            log['rebind_selected'] = bool(primary and primary[0][1].startswith('rebound-'))
        return primary, status, dict(log, fit_charge=0, scope_charge=0, rules=0)

    keys = tuple(key for key in keys if key[0] == 0)
    base = primary[0][2] if primary else ()
    choices = ((), *((command,) for command in capability.allowed_commands if command != world.interface.fallback))
    reserve = (world.interface.horizon+1)*len(pressures(capability))*SCREEN_RESETS*len(RULE_LIMITS)
    traces = []
    record = traces.append if history_estimator is not None else None
    logged = tuple(fitting_trials(world, checked, reference, capability, keys, choices, base, deadline-reserve, seed, floor, score,
                                  record_history=record))
    fitted_at = checked.spent
    log.update(randomized_trials=len(logged), randomized_digest=sha256(repr(logged).encode()).hexdigest())
    if logged and not logged[-1][-1]:
        return (), 'mode_mismatch', dict(log, fit_charge=fitted_at-before, scope_charge=0, rules=0)
    fitted = estimate(keys, choices, logged, condition_on_reach=condition_on_reach)
    if history_estimator is not None:
        fitted = history_estimator(keys, choices, logged, traces, fitted)
        log['history_rules'] = sum(key[0] > 0 for key, _ in fitted)
    proposals = tuple(dict.fromkeys((*fitted[:limit], *base) for limit in RULE_LIMITS)) if fitted else ()
    nominated = [(f'factorial-{index}', rules) for index, rules in enumerate(proposals)]
    accepted, status = screen(world, checked, reference, capability, nominated, deadline, floor, score)
    ranked = tuple(sorted((*accepted, *primary), reverse=True))
    if retained:
        log['rebind_selected'] = bool(ranked and ranked[0][1].startswith('rebound-'))
    return ranked, status, dict(
        log, fit_charge=fitted_at-before, scope_charge=checked.spent-fitted_at, rules=len(fitted))


def case(task):
    panel_index, *identity = task
    builders = (surveyed_proposal, partial(fit, condition_on_reach=False), partial(fit, condition_on_reach=True))
    rows = [dict(arm=arm, **assess(identity, build=builder, fit_limit=FIT_BUDGET, panel=PANELS[panel_index]))
            for arm, builder in zip(ARMS, builders, strict=True)]
    if rows[1]['randomized_digest'] != rows[2]['randomized_digest']:
        raise ValueError('the two estimators must use the same protected assignment stream')
    return rows


def report(output, workers):
    tasks = [(index, family, law, draw) for index, panel in enumerate(PANELS)
             for family, spec in panel.FAMILIES.items() if spec.qualified
             for law, draw in product(panel.regimes(family), DRAWS)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = [row for batch in pool.map(case, tasks, chunksize=2) for row in batch]
    write_csv(output, rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=3)
    report(**vars(parser.parse_args()))
