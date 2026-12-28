"""Screen routed event policies by the full trajectories they share."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from math import sqrt
from pathlib import Path
from random import Random
from statistics import mean, stdev

from confirmatory.study import write_csv
from wide_transfer import protected_prefix_panel as design
from wide_transfer.core import episode
from wide_transfer.decision_switch_audit import changed_decision
from wide_transfer.disagreement_event_development import audit_policy, assess, restore_feedback
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.event_bank_quality_development import event_banks, score
from wide_transfer.event_logging_cover import balanced_cover, default_weights
from wide_transfer.monitored_composition_evaluation import live_at
from wide_transfer.monitored_stage_counts import verified_shard
from wide_transfer.protected_prefix_study import roster
from wide_transfer.protected_prefix_transfer import ARMS
from wide_transfer.transport_learner import CheckedTrials


LAWS = ('dynamics', 'misdirected')
METHODS = ('incumbent', 'shared_gain', 'shared_lower_score')
CENTERED = ('centered_gain', 'centered_lower_score')
COVERED = ('covered_gain', 'covered_lower_score')
SHARDS_PER_FAMILY = 20
LOG_TRIALS, CHECK_RESETS = 48, 48
MIN_CHANGED, MIN_EFFECTIVE, FIT_MARGIN = 3, 12, .02


def screen(world, policies, seed, weights=None):
    """Use complete command agreement to compute the logged-path propensity."""
    if len(policies) == 1:
        return []
    if weights is None:
        weights = (len(policies) - 1, *(4 for _ in policies[1:]))
    total = sum(weights)
    rng = Random(f'shared-event-bank:{seed}')
    checked = CheckedTrials(world)
    log = []
    cap = world.interface.horizon + 1
    for assigned in rng.choices(range(len(policies)), weights, k=LOG_TRIALS):
        trial = episode(checked, checked.spent + cap, policies[assigned])
        if not trial.trace or not trial.trace[-1][2].done or trial.returned < world.baseline or world.blocked:
            raise ValueError('a logger left the protected complete-episode interface')
        compatible = frozenset(index for index, policy in enumerate(policies) if not changed_decision(trial, policy))
        if assigned not in compatible:
            raise ValueError('the logged policy must reproduce its exact realized commands')
        inverse = total / sum(weights[index] for index in compatible)
        log.append((compatible, inverse, world.raw - world.baseline))
    return log


def centers(log, anchor):
    """Use earlier incumbent-compatible returns to forecast the next common credit."""
    weight, numerator = 4., 4. * anchor
    prediction = []
    for compatible, inverse, value in log:
        prediction.append(numerator / weight)
        if 0 in compatible:
            weight += inverse
            numerator += inverse * value
    return prediction


def rank(log, count, center, methods):
    estimates = [(0., 0., LOG_TRIALS)]
    shared, lower = {0: FIT_MARGIN}, {0: FIT_MARGIN}
    for index in range(1, count):
        candidate_only, incumbent_only, weights_seen, contrasts = 0, 0, [], []
        harm = False
        for (compatible, inverse, value), offset in zip(log, center, strict=True):
            candidate, incumbent = index in compatible, 0 in compatible
            candidate_only += candidate and not incumbent
            incumbent_only += incumbent and not candidate
            contrasts.append((int(candidate) - int(incumbent)) * inverse * (value - offset))
            if candidate:
                weights_seen.append(inverse)
                harm |= value < 0.
        effective = sum(weights_seen)**2 / sum(weight**2 for weight in weights_seen) if weights_seen else 0.
        effect, error = mean(contrasts), stdev(contrasts) / sqrt(len(contrasts))
        estimates.append((effect, error, effective))
        if min(candidate_only, incumbent_only) >= MIN_CHANGED and effective >= MIN_EFFECTIVE and not harm:
            shared[index], lower[index] = effect, effect - error
    winners = max(shared, key=shared.get), max(lower, key=lower.get)
    return dict(zip(methods, winners, strict=True)), estimates


def methods_for(centering, coverage):
    if coverage:
        return ('incumbent', *CENTERED, *COVERED)
    return (*METHODS, *CENTERED) if centering else METHODS


def evaluate(request):
    row, centering, coverage = request
    methods = methods_for(centering, coverage)
    family, law, draw = (row[key] for key in ('family', 'regime', 'draw'))
    record = row['arms'][ARMS[2]]
    repair, clock = record['repair'], row['clocks'][1]
    lease = live_at(record['timeline'], clock)
    ready = (lease is not None and repair is not None and repair['approved'] and repair['parent'] is not None
             and row['switch'] <= repair['start'] <= repair['finish'] <= clock
             and lease == live_at(record['timeline'], repair['finish']))
    if not ready:
        return [dict(family=family, law=law, draw=draw, method=method, eligible=False) for method in methods]
    seed = f'archived-shared-event:{family}:{law}:{draw}'
    width = row['ceiling'] - row['baseline']['value']
    world = design.Episodes(family, law, 0, f'bank-logging:{seed}')
    horizon = world.interface.horizon
    try:
        reference = DeadlineController(design.reference(world))
        bank = event_banks(reference, repair['parent'], repair['event_evidence'], horizon)['routed_repeats']
        policies = [restore_feedback(candidate, lease[0], horizon) for candidate in bank]
        log = screen(world, policies, seed)
        raw_choices, estimates = rank(log, len(policies), [0.] * len(log), METHODS[1:])
        choices = dict(incumbent=0, **({} if coverage else raw_choices))
        estimates_by_method = dict.fromkeys(METHODS, estimates)
        if centering or coverage:
            event = repair['event_evidence']
            prior = event.get('baseline', ()) if event is not None else ()
            anchor = mean(prior) - world.baseline if prior else 0.
            adjustments = centers(log, anchor)
            selected, calibrated = rank(log, len(policies), adjustments, CENTERED)
            choices.update(selected)
            estimates_by_method.update(dict.fromkeys(CENTERED, calibrated))
        charge = world.spent
    finally:
        world.close()
    source_data = dict.fromkeys(choices, (charge, log))
    predicted_minimum = {}
    if coverage:
        paths = event['paths'] if event is not None else ()
        weights, groups = balanced_cover(policies, paths, horizon)
        coverage_world = design.Episodes(family, law, 0, f'bank-logging:{seed}')
        try:
            covered_log = screen(coverage_world, policies, seed, weights)
            covered_cost = coverage_world.spent
        finally:
            coverage_world.close()
        selected, estimates = rank(covered_log, len(policies), centers(covered_log, anchor), COVERED)
        choices.update(selected)
        estimates_by_method.update(dict.fromkeys(COVERED, estimates))
        source_data.update(dict.fromkeys(COVERED, (covered_cost, covered_log)))
        if groups:
            nominal = default_weights(len(policies))
            for method in choices:
                mass = weights if method in COVERED else nominal
                predicted_minimum[method] = min(sum(mass[index] for index in group) for group in groups)
    comparisons = {}
    base, _ = score(family, law, f'bank-rank-check:{seed}', policies[0], CHECK_RESETS)
    for index in dict.fromkeys(choices.values()):
        audit_world = design.Episodes(family, law, 0, f'bank-audit:{seed}')
        try:
            candidate = policies[index]
            guarded, approved, _, interactions, audit_losses = audit_policy(audit_world, reference, candidate, seed)
        finally:
            audit_world.close()
        guarded_value, guarded_losses = assess(family, law, seed, guarded, width)
        check, losses = score(family, law, f'bank-rank-check:{seed}', candidate, CHECK_RESETS)
        comparisons[index] = dict(approved=approved, changed=bool(index), independent_effect=check - base,
                                  proposed_losses=losses,
                                  audit_interactions=interactions, audit_losses=audit_losses,
                                  released_gain=guarded_value if approved else 0.,
                                  released_losses=guarded_losses if approved else 0)
    outcomes = []
    for method, index in choices.items():
        forecast, error, effective = estimates_by_method[method][index]
        value = comparisons[index]
        charge, method_log = source_data[method]
        outcomes.append(dict(family=family, law=law, draw=draw, method=method, eligible=True, proposals=len(bank),
                             screen_interactions=charge, screen_losses=sum(value < 0. for _, _, value in method_log),
                             shared_policies=mean(len(match) for match, _, _ in method_log) if method_log else 1.,
                             forecast=forecast, standard_error=error, estimated_effective=effective,
                             optimism=forecast - value['independent_effect'], **value))
        if method in predicted_minimum:
            outcomes[-1]['predicted_minimum'] = predicted_minimum[method]
    return outcomes


def cases(source, centering, coverage=False):
    seal = design.lock()
    for family, spec in design.FAMILIES.items():
        if not spec.qualified:
            continue
        for shard in range(SHARDS_PER_FAMILY):
            pending = set(roster(design, family, shard))
            cohort = 6 if coverage else 4 + centering
            selected = design.DRAWS[shard + cohort * design.SHARDS[family]]
            path = source / f'{family}-{shard}.jsonl.gz'
            _, rows = verified_shard(path, seal)
            for row in rows:
                identity = row['family'], row['regime'], row['draw']
                pending.remove(identity)
                if identity[1] in LAWS and identity[2] == selected:
                    yield row, centering, coverage
            if pending:
                raise ValueError(f'original shard omitted a registered draw in {path.name}')


def report(source, output, centering, coverage):
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = [row for group in pool.map(evaluate, cases(source, centering, coverage), chunksize=1) for row in group]
    cells = []
    methods = methods_for(centering, coverage)
    for family, spec in design.FAMILIES.items():
        if not spec.qualified:
            continue
        for law in LAWS:
            for method in methods:
                group = [row for row in rows if (row['family'], row['law'], row['method']) == (family, law, method)]
                if len(group) != SHARDS_PER_FAMILY:
                    raise ValueError('the shared event comparison lost a disclosed identity')
                eligible = [row for row in group if row['eligible']]
                selected = [row for row in eligible if row['changed']]
                changes = ('changed', 'approved', 'screen_losses', 'proposed_losses', 'audit_losses', 'released_losses')
                averages = ('proposals', 'released_gain', 'independent_effect', 'screen_interactions', 'shared_policies')
                calibration = ('forecast', 'standard_error', 'optimism', 'estimated_effective')
                predicted = [row['predicted_minimum'] for row in eligible if 'predicted_minimum' in row]
                cells.append(dict(family=family, law=law, method=method, draws=len(group), eligible=len(eligible),
                                  **{key: sum(row[key] for row in eligible) for key in changes},
                                  **{key: mean(row[key] for row in eligible) for key in averages},
                                  **{key: mean(row[key] for row in selected) for key in calibration if selected}))
                if predicted:
                    cells[-1]['predicted_minimum'] = mean(predicted)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / 'draws.csv', rows)
    write_csv(output / 'cells.csv', cells)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    variant = parser.add_mutually_exclusive_group()
    variant.add_argument('--centering', action='store_true')
    variant.add_argument('--coverage', action='store_true')
    report(**vars(parser.parse_args()))
