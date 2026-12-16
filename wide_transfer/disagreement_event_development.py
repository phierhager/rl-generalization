"""Replay complete event policies fitted from protected first-disagreement evidence."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from random import Random
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer import protected_prefix_panel as design
from wide_transfer.core import episode
from wide_transfer.decision_guard import DecisionGuard, EvidenceEpisodes
from wide_transfer.decision_switch_audit import changed_decision
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.event_timed_repair import EVENT, RESERVE, DISCOVERY_EPISODES, EventDecision, compile_program
from wide_transfer.feedback_composition import FollowupDecision, followup_program
from wide_transfer.feedback_role_guard import MINIMUM_ADDITIONAL, ROLE_TRIALS
from wide_transfer.feedback_role_scope import RoleGuard, fit
from wide_transfer.gain_allocation import ARMS as ALLOCATIONS, collect, verify
from wide_transfer.guarded_transfer import OPERATIONAL, SCOPE_EPISODES, SCOPE_REPEATS
from wide_transfer.monitored_composition_evaluation import live_at
from wide_transfer.monitored_stage_counts import verified_shard
from wide_transfer.protected_prefix_repair import AUDIT_TAIL
from wide_transfer.protected_prefix_study import roster
from wide_transfer.protected_prefix_transfer import ARMS as PREVIOUS_ARMS
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.triggered_audit_transfer import CLOCK


LAWS = ('dynamics', 'misdirected')
METHODS = ('incumbent', 'whole_trajectory', 'first_disagreement')
SHARDS_PER_FAMILY = 24
ASSESSMENTS = 24
SCREEN_ROUNDS = (RESERVE - DISCOVERY_EPISODES) // 6


class EventAlternatives(EventDecision):
    """Allow the first occurrence of either of two independently seen readings."""

    def __init__(self, reference, plan, span, patterns, horizon):
        super().__init__(reference, plan, (EVENT, *span, *patterns[0]), horizon)
        self.patterns = frozenset(patterns)

    def matches(self, context):
        return (not context.used and self.first <= context.age <= self.last and context.previous is not None
                and context.previous != context.observation
                and (('enter', context.observation) in self.patterns or ('leave', context.previous) in self.patterns))


def alternatives(log, parent):
    """Diversify the old event proposals with one union of observed triggers."""
    if not log or not log['patterns']:
        return ()
    span = tuple(log['window'])
    low, _ = span
    old_rule = parent[1]
    old = tuple(old_rule[-2:]) if old_rule is not None and old_rule[0] == EVENT else None
    patterns = [tuple(pattern) for pattern in log['patterns'] if tuple(pattern) != old]

    def novelty(pattern):
        kind, token = pattern
        new = sum(token not in path[:low] for path in log['paths'])
        return new, kind == 'enter'

    patterns.sort(key=novelty, reverse=True)
    distinct, tokens = [], {old[1]} if old is not None else set()
    for pattern in patterns:
        if pattern[1] not in tokens:
            distinct.append(pattern)
            tokens.add(pattern[1])
    result = [(span, (pattern,)) for pattern in distinct[:2]]
    union = tuple(([old] if old is not None else distinct[1:2]) + distinct[:1])
    if len(union) == 2:
        result.append((span, union))
    return tuple(result)


def event_policy(reference, parent, horizon, alternative):
    if alternative is None:
        return compile_program(reference, parent, horizon)
    span, patterns = alternative
    return DeadlineController(EventAlternatives(reference, parent[0], span, patterns, horizon))


def screen(world, reference, parent, candidates, seed, floor):
    """Rank the same randomized experiments with two different gain estimands."""
    start = world.spent
    horizon = world.interface.horizon
    checked = CheckedTrials(world)
    policies = [event_policy(reference, parent, horizon, item) for item in (None, *candidates)]
    bank = [([], []) for _ in candidates]
    rng = Random(f'event-screen:{seed}')
    for _ in range(SCREEN_ROUNDS):
        orders = [(index, arm) for index in range(len(candidates)) for arm in (0, 1)]
        rng.shuffle(orders)
        for index, arm in orders:
            pair = policies[0], policies[index + 1]
            trial = episode(checked, checked.spent + horizon + 1, pair[arm])
            differs = changed_decision(trial, pair[1 - arm])
            if world.blocked or trial.returned < floor:
                raise ValueError('the event screen left the verified exploration envelope')
            bank[index][arm].append((world.raw, differs))

    whole, informed = {None: 0.02}, {None: 0.02}
    for option, samples in zip(candidates, bank, strict=True):
        base, proposed = samples
        base_changed, candidate_changed = (tuple(value for value, different in arm if different) for arm in samples)
        if min(len(base_changed), len(candidate_changed)) < 2 or min(value for value, _ in proposed) < floor:
            continue
        whole[option] = mean(value for value, _ in proposed) - mean(value for value, _ in base)
        exposure = (len(base_changed) + len(candidate_changed)) / (len(base) + len(proposed))
        informed[option] = exposure * (mean(candidate_changed) - mean(base_changed))
    winners = None, max(whole, key=whole.get), max(informed, key=informed.get)
    return dict(zip(METHODS, winners, strict=True)), world.spent - start


def restore_feedback(parent, proposal, horizon):
    if not followup_program(proposal):
        return parent
    start, rules = proposal[1][-2:]
    return DeadlineController(FollowupDecision(parent, start, rules, horizon))


def scope(augmented, reference, candidate, horizon, floor, score):
    checked = CheckedTrials(augmented)
    unscoped = DeadlineController(DecisionGuard(candidate, candidate, horizon, {}, True))
    samples = []
    for _ in range(SCOPE_EPISODES):
        trial = episode(checked, checked.spent + horizon + 1, unscoped)
        samples.append((trial, score(trial)))
    known = fit(samples, reference, candidate, floor, SCOPE_REPEATS)
    strict = DeadlineController(RoleGuard(reference, candidate, horizon, known, False))
    if not known.roles:
        return strict
    shared = DeadlineController(RoleGuard(reference, candidate, horizon, known, True))
    world = augmented.environment
    world.set_challenge(True)
    try:
        trials = []
        for _ in range(ROLE_TRIALS):
            trial = episode(checked, checked.spent + horizon + 1, shared)
            trials.append((score(trial), changed_decision(trial, strict)))
    finally:
        world.set_challenge(False)
    extra = sum(different for _, different in trials)
    return shared if extra >= MINIMUM_ADDITIONAL and min(value for value, _ in trials) >= floor else strict


def audit_policy(world, reference, candidate, seed, scope_fitter=scope, *, allowance=CLOCK[1]):
    horizon, floor = world.interface.horizon, world.baseline
    trials = allowance - SCOPE_EPISODES - ROLE_TRIALS
    if trials <= 0:
        raise ValueError('reserve complete scope fitting and at least one independent trial')
    augmented = EvidenceEpisodes(world, world.read_before_action)

    def score(_trial):
        return world.raw

    guarded = scope_fitter(augmented, reference, candidate, horizon, floor, score)
    baseline = DeadlineController(DecisionGuard(reference, reference, horizon, {}, True))
    start = world.spent
    limit = start + trials * (horizon + 1)
    audit = collect(augmented, baseline, guarded, trials, limit, seed, floor, AUDIT_TAIL, ALLOCATIONS[2], score,
                    reject_unsafe=True)
    if audit is None:
        raise ValueError('the independent reassessment omitted its original audit allowance')
    verify(audit, trials, seed, floor, AUDIT_TAIL, ALLOCATIONS[2], reject_unsafe=True)
    return guarded, audit.approved, len(audit.episodes), world.spent - start, sum(item.value < floor for item in audit.episodes)


def certify(family, law, seed, parent, proposal, alternative):
    world = design.Episodes(family, law, 0, f'event-audit:{seed}')
    try:
        horizon = world.interface.horizon
        reference = DeadlineController(design.reference(world))
        candidate = restore_feedback(event_policy(reference, parent, horizon, alternative), proposal, horizon)
        return audit_policy(world, reference, candidate, seed)
    finally:
        world.close()


def assess(family, law, seed, policy, width):
    world = design.Episodes(family, law, 0, f'event-assessment:{seed}')
    horizon = world.interface.horizon
    try:
        checked = CheckedTrials(EvidenceEpisodes(world, world.read_before_action))
        returns = []
        for _ in range(ASSESSMENTS):
            trial = episode(checked, checked.spent + horizon + 1, policy)
            if world.blocked or trial.returned < world.baseline:
                raise ValueError('a scored policy left the registered protection interface')
            returns.append(world.raw)
        return (mean(returns) - world.baseline) * OPERATIONAL / width, sum(value < world.baseline for value in returns)
    finally:
        world.close()


def examine(source):
    family, law, draw = (source[key] for key in ('family', 'regime', 'draw'))
    record = source['arms'][PREVIOUS_ARMS[2]]
    repair, clock = record['repair'], source['clocks'][1]
    lease = live_at(record['timeline'], clock)
    eligible = (lease is not None and repair is not None and repair['approved'] and repair['parent'] is not None
                and source['switch'] <= repair['start'] <= repair['finish'] <= clock
                and lease == live_at(record['timeline'], repair['finish']))
    if not eligible:
        return [dict(family=family, law=law, draw=draw, method=method, eligible=False) for method in METHODS]
    seed = f'archived-event-screen:{family}:{law}:{draw}'
    width = source['ceiling'] - source['baseline']['value']
    world = design.Episodes(family, law, 0, f'event-screen:{seed}')
    parent = repair['parent']
    options = alternatives(repair['event_evidence'], parent)
    try:
        reference = DeadlineController(design.reference(world))
        selection, screen_cost = screen(world, reference, parent, options, seed, world.baseline)
    finally:
        world.close()
    comparisons = {}
    for alternative in dict.fromkeys(selection.values()):
        policy, approved, episodes, interactions, audit_losses = certify(family, law, seed, parent, lease[0], alternative)
        gain, losses = assess(family, law, seed, policy, width)
        comparisons[alternative] = dict(approved=approved, audit_episodes=episodes, audit_interactions=interactions,
                                        protected_audit_losses=audit_losses, proposed_raw_losses=losses,
                                        proposed_gain=gain, released_gain=gain if approved else 0.,
                                        released_raw_losses=losses if approved else 0)
    return [dict(family=family, law=law, draw=draw, method=method, eligible=True, options=len(options),
                 changed=selected is not None, screen_interactions=screen_cost, **comparisons[selected])
            for method, selected in selection.items()]


def cases(source):
    seal = design.lock()
    for family, spec in design.FAMILIES.items():
        if not spec.qualified:
            continue
        for shard in range(SHARDS_PER_FAMILY):
            path = source / f'{family}-{shard}.jsonl.gz'
            expected = set(roster(design, family, shard))
            target = design.DRAWS[shard + 2 * design.SHARDS[family]]
            _, rows = verified_shard(path, seal)
            for row in rows:
                identity = tuple(row[key] for key in ('family', 'regime', 'draw'))
                expected.remove(identity)
                if identity[1] in LAWS and identity[2] == target:
                    yield row
            if expected:
                raise ValueError(f'original source is incomplete at {family}/{shard}')


def summarize(rows):
    for family, spec in design.FAMILIES.items():
        if not spec.qualified:
            continue
        for law in LAWS:
            for method in METHODS:
                population = [row for row in rows if (row['family'], row['law'], row['method']) == (family, law, method)]
                if len(population) != SHARDS_PER_FAMILY:
                    raise ValueError('the disclosed cohort changed its strided draw identities')
                sample = [row for row in population if row['eligible']]
                yield dict(family=family, law=law, method=method, draws=len(population), eligible=len(sample),
                           **{key: sum(row[key] for row in sample)
                              for key in ('approved', 'changed', 'protected_audit_losses', 'released_raw_losses')},
                           **{key: mean(row[key] for row in sample)
                              for key in ('proposed_gain', 'released_gain', 'audit_interactions', 'screen_interactions')})


def report(source, output):
    rows = []
    with ProcessPoolExecutor(max_workers=4) as pool:
        for result in pool.map(examine, cases(source), chunksize=1):
            rows.extend(result)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / 'draws.csv', rows)
    write_csv(output / 'cells.csv', list(summarize(rows)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    report(**vars(parser.parse_args()))
