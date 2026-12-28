"""Test which public histories belong in an offline recurrent-fault certificate."""

import argparse
from collections import defaultdict
from fractions import Fraction
from functools import cache
from itertools import product
from pathlib import Path
from statistics import mean

from scipy.stats import hypergeom

from confirmatory.study import write_csv
from wide_transfer import offline_concurrent_causal_guard as guard
from wide_transfer import offline_concurrent_harm_bound as evidence
from wide_transfer.concurrent_fault_information_bound import WAIT


TASK = guard.task
SCOPES = 2, 3, 4
VETOES = tuple(range(min(SCOPES), TASK.HORIZON + 2))
WORLDS = (1, .35), (2, .35), (3, .35), (4, .35), (3, 0.)
LOG_SIZES = 8, 16, 32, 64, 128
SCOPE_TAIL = RISK_TAIL = .025


def next_streak(streak, index, action):
    left, right = guard.STATES[index]
    return streak + 1 if left == right and action == 2 else 0


def longest_streak(states, actions):
    streak, maximum = 0, 0
    for index, action in zip(states, actions, strict=True):
        streak = next_streak(streak, index, action)
        maximum = max(maximum, streak)
    return maximum


def logger_depths(logger):
    """Enumerate longest-streak probabilities under the declared logging law."""
    available = TASK.known.COMMANDS
    mappings = tuple(product(available, repeat=len(guard.STATES))) if logger == 'episode_mapping' else (None,)
    depths = defaultdict(Fraction)
    for mapping in mappings:
        flow = {(index, 0, 0): Fraction(1, len(guard.STATES)) for index in range(len(guard.STATES))}
        for _ in range(TASK.HORIZON):
            updated = defaultdict(Fraction)
            for (index, streak, maximum), mass in flow.items():
                options = available if mapping is None else (mapping[index],)
                for action in options:
                    run = next_streak(streak, index, action)
                    for nxt, probability in guard.successors(index, action):
                        updated[nxt, run, max(maximum, run)] += mass * probability / len(options)
            flow = updated
        for (_, _, maximum), mass in flow.items():
            depths[maximum] += mass / len(mappings)
    return dict(depths)


@cache
def consequences(mapping, veto):
    flow = {(index, 0, 0, 0, False): Fraction(1, len(guard.STATES)) for index in range(len(guard.STATES))}
    for _ in range(TASK.HORIZON):
        updated = defaultdict(Fraction)
        for (index, hits, streak, maximum, active), weight in flow.items():
            action = mapping[index]
            if next_streak(streak, index, action) >= veto:
                action = WAIT
            run = next_streak(streak, index, action)
            onward = hits + (action != WAIT), run, max(maximum, run), active or action != WAIT
            for nxt, probability in guard.successors(index, action):
                updated[nxt, *onward] += weight * probability
        flow = updated

    grouped = defaultdict(Fraction)
    for (_, hits, _, maximum, active), weight in flow.items():
        grouped[hits, maximum, active] += weight
    exposure = sum(p for (_, _, active), p in grouped.items() if active)
    nominal = sum(p * guard.terminal_reward(hits) for (hits, _, _), p in grouped.items())
    return grouped, exposure, nominal


@cache
def forecast(mapping, veto, scope):
    grouped, exposure, nominal = consequences(mapping, veto)
    outcomes = tuple((hits, p) for (hits, maximum, _), p in grouped.items() if maximum >= scope)
    risk = sum(p for _, p in outcomes) / exposure if exposure else 0.
    penalty = sum(p * (guard.terminal_reward(hits) + TASK.STRESS_LOSS) for hits, p in outcomes)
    return float(nominal), float(penalty), float(risk)


@cache
def upper_interval(losses, exposures):
    return evidence.upper_binomial(losses, exposures, RISK_TAIL) if exposures else 1.


@cache
def unusually_nested(eligible, inner, losses, inner_losses, contrasts):
    return hypergeom.sf(inner_losses - 1, eligible, inner, losses) < SCOPE_TAIL / contrasts


def model_limits(longest, losses):
    enclosed = {scope: sum(length >= scope for length in longest) for scope in SCOPES}
    failure = {scope: sum(lost and length >= scope for length, lost in zip(longest, losses, strict=True))
               for scope in SCOPES}
    all_losses = sum(losses)
    compatible, checked = {}, {}
    for scope in SCOPES:
        if failure[scope] != all_losses:
            continue
        rate = upper_interval(all_losses, enclosed[scope])
        compatible[scope] = rate
        inner = tuple(candidate for candidate in SCOPES if candidate > scope)
        rejected = all_losses and any(unusually_nested(enclosed[scope], enclosed[s], all_losses, failure[s], len(inner))
                                      for s in inner)
        if not rejected:
            checked[scope] = rate
    return compatible, checked


def select(mapping, admitted):
    if not admitted:
        return 0., 0
    options = []
    for veto in VETOES:
        projections = [(bound, forecast(mapping, veto, scope)) for scope, bound in admitted.items()]
        if all(bound * harm <= float(TASK.HARM_CAP) for bound, (_, _, harm) in projections):
            options.append((min(nominal - bound * penalty for bound, (nominal, penalty, _) in projections), veto))
    return max(options)


def outcome(mapping, veto, scope, eta):
    if not veto:
        return 0., 0.
    nominal, penalty, harm = forecast(mapping, veto, scope)
    return nominal - eta * penalty, eta * harm


def study(first, draws):
    namespace = 'disclosed-nested-trigger-scope'
    for draw, logger, histories, shocks in evidence.matched_logs(first, draws, namespace):
        depth = tuple(longest_streak(states, actions) for states, actions, _ in histories)
        for scope, eta in WORLDS:
            exposures = tuple(length >= scope for length in depth)
            losses = tuple(exposed and shock < eta for exposed, shock in zip(exposures, shocks, strict=True))
            tagged = tuple((states, actions, exposed) for (states, actions, _), exposed in zip(histories, exposures, strict=True))
            for count, mapping, _, _, _ in evidence.log_measurements(tagged, shocks, eta):
                if count not in LOG_SIZES:
                    continue
                compatible, checked = model_limits(depth[:count], losses[:count])
                lower = float(guard.guard_value(mapping, False))
                decision = (('fixed_third_veto', lower, 3, True, 1),
                            ('failure_support', *select(mapping, compatible), scope in compatible, len(compatible)),
                            ('nested_scope_audit', *select(mapping, checked), scope in checked, len(checked)))
                for arm, certified, veto, kept, size in decision:
                    actual, harm = outcome(mapping, veto, scope, eta)
                    yield dict(draw=draw, logger=logger, true_scope=scope, eta=eta, logs=count, arm=arm,
                               certified_gain=certified, actual_gain=actual, conditional_harm=harm, veto=veto,
                               true_scope_kept=kept, models=size, above_harm=harm > float(TASK.HARM_CAP))


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row['logger'], row['true_scope'], row['eta'], row['logs'], row['arm']].append(row)
    for (logger, scope, eta, logs, arm), cases in sorted(groups.items()):
        yield dict(logger=logger, true_scope=scope, eta=eta, logs=logs, arm=arm, draws=len(cases),
                   **{key: mean(row[key] for row in cases) for key in ('certified_gain', 'actual_gain', 'conditional_harm',
                                                                     'true_scope_kept', 'models', 'above_harm')},
                   refused=mean(row['veto'] == 0 for row in cases), at_least_third=mean(row['veto'] >= 3 for row in cases))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--first-draw', type=int, required=True)
    cli.add_argument('--draws', type=int, default=512)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--summary', type=Path, required=True)
    args = cli.parse_args()
    outcomes = list(study(args.first_draw, args.draws))
    write_csv(args.output, outcomes)
    write_csv(args.summary, list(summarize(outcomes)))
