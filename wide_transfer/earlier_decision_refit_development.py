"""Refit earlier decisions while preserving the learned recurring continuation."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from random import Random
from statistics import mean

from confirmatory.study import read_csv, read_json, write_csv
from wide_transfer import context_repair_panel as design
from wide_transfer.context_balanced_probes import protected_trial
from wide_transfer.context_repair import ARMS, context_ticket, proposal
from wide_transfer.context_repair_diagnostics import registered_cases
from wide_transfer.core import episode
from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.decision_history import estimate, history_role, probe_actions
from wide_transfer.decision_switch_audit import changed_decision
from wide_transfer.disagreement_event_development import audit_policy
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.guarded_transfer import OPERATIONAL
from wide_transfer.history_qualification import history_scope
from wide_transfer.history_repair_study import tuples
from wide_transfer.monitored_composition_evaluation import live_at
from wide_transfer.transport_learner import CheckedTrials


LAW, OFFSETS = 'dynamics', (30, 32, 33)
DRAWS, DISCOVERY, TEST_RESETS, ASSESSMENTS = 10, 12, 64, 48


class EarlierPatch:
    def __init__(self, previous, replacements):
        self.previous, self.replacements = previous, replacements
        self.representation = previous.representation
        self.fallback, self.guards, self.table = previous.fallback, {}, {}

    def replacement(self, state, remaining):
        if self.previous.base.decision(state) is None:
            return self.replacements.get((remaining, state.observation))

    def action(self, state, remaining, abort=False):
        if abort:
            return self.fallback
        command = self.replacement(state, remaining)
        return self.previous.action(state, remaining) if command is None else command


class EarlierProbe(EarlierPatch):
    def __init__(self, previous, target, readings, draw):
        super().__init__(previous, {})
        self.target, self.readings, self.draw = target, readings, draw
        self.reading = self.command = None

    def replacement(self, state, remaining):
        if remaining == self.target and state.observation in self.readings and self.previous.base.decision(state) is None:
            self.reading = state.observation
            self.command = self.draw(self.reading)
            return self.command


def combined_role(policy, context, action, evidence):
    patch = policy.base
    if isinstance(patch, EarlierPatch):
        remaining = patch.previous.base.horizon - context.age
        if patch.replacement(context, remaining) == action:
            return (remaining, context.observation), action, evidence, context.last_command
        return history_role(patch.previous, context, action, evidence)
    return history_role(policy, context, action, evidence)


def discover(checked, reference, candidate, floor):
    cap = checked.interface.horizon + 1
    outputs, readings = Counter(), defaultdict(Counter)
    for _ in range(DISCOVERY):
        trace = protected_trial(checked, candidate, floor, checked.spent + cap)
        state = candidate.representation.start(trace.observation)
        base = reference.representation.start(trace.observation)
        for remaining, action, outcome in trace.trace:
            if candidate.base.decision(state) is None and remaining > 1:
                readings[remaining][state.observation] += 1
                outputs[remaining] += action != reference.action(base, remaining)
            state = candidate.representation.advance(state, action, outcome.observation)
            base = reference.representation.advance(base, action, outcome.observation)
    places = sorted((t for t in outputs if outputs[t] >= 3), key=lambda t: (-outputs[t], -t))[:2]
    return {t: frozenset(token for token, _ in sorted(readings[t].items(), key=lambda x: (-x[1], x[0]))[:2]) for t in places}


def fit(world, reference, candidate, seed):
    checked = CheckedTrials(world)
    floor, actions, cap = world.baseline, probe_actions(world.interface), world.interface.horizon + 1
    candidates = discover(checked, reference, candidate, floor)
    random = Random(f'earlier-action:{seed}')
    options = {}
    for time, readings in candidates.items():
        records, blocks = [], defaultdict(list)

        def choose(reading):
            block = blocks[reading, fold]
            if not block:
                block.extend(actions)
                random.shuffle(block)
            return block.pop()

        for index in range(TEST_RESETS):
            fold = index % 2
            test = EarlierProbe(candidate, time, readings, choose)
            protected_trial(checked, DeadlineController(test), floor, checked.spent + cap)
            if test.reading is not None:
                records.append((test.reading, test.command, world.raw, fold))
        _, replacements = estimate(records, lambda reading: reading, floor)
        options.update({(time, reading): command for reading, command in replacements.items()})
    return options, checked.spent


def assessment(family, seed, policy, against, *, guarded):
    world = design.Episodes(family, LAW, 0, seed)
    try:
        checked = CheckedTrials(EvidenceEpisodes(world, world.read_before_action) if guarded else world)
        cap = world.interface.horizon + 1
        values, changes = [], 0
        for reset in range(ASSESSMENTS):
            world.task.resets.seed(f'{seed}:request:{reset}')
            trade = episode(checked, checked.spent + cap, policy)
            if not trade.trace or not trade.trace[-1][-1].done or trade.returned < world.baseline or world.blocked:
                raise ValueError('earlier decisions must preserve the protected audit interface')
            values.append(world.raw)
            changes += changed_decision(trade, against)
        return mean(values), sum(value < world.baseline for value in values), changes
    finally:
        world.close()


def timed_patch(world, reference, original, seed):
    commands, interactions = fit(world, reference, original, seed)
    return DeadlineController(EarlierPatch(original, commands)), len(commands), interactions


def study(row, both, *, make_patch=timed_patch, role_key=combined_role, study_name='earlier-decision-refit'):
    family, draw = row['family'], row['draw']
    ticket = tuples(live_at(row['arms'][ARMS[-1]]['timeline'], row['clocks'][-1]))
    if not context_ticket(ticket):
        raise ValueError('the earlier refit needs a registered live repair')
    seed = f'{study_name}:{family}:{draw}'
    world = design.Episodes(family, LAW, 0, f'fit:{seed}')
    try:
        horizon, baseline = world.interface.horizon, row['baseline']['value']
        reference = DeadlineController(design.reference(world))
        original = proposal(reference, ticket[1], ticket[2], horizon, True)
        replacement, changes, interactions = make_patch(world, reference, original, seed)
    finally:
        world.close()
    outputs, audited_versions = [], []
    for arm, revised in (('same_candidate', original), ('earlier_refit', replacement)):
        test = design.Episodes(family, LAW, 0, f'audit:{seed}')
        try:
            scope = partial(history_scope, role_key=role_key)
            audit = audit_policy(test, reference, revised, seed, scope)
            audited_versions.append((arm, revised, audit))
        finally:
            test.close()
    control_guard = audited_versions[0][2][0]
    width = row['ceiling'] - baseline
    for arm, revised, audit in audited_versions:
        scoped, approved, episodes, audited, risks = audit
        payoff, losses, guarded_changes = (assessment(family, f'assess:{seed}', scoped, control_guard, guarded=True)
                                           if approved else (baseline, 0, 0))
        free_payoff, free_losses, unguarded_changes = assessment(family, f'free:{seed}', revised, original, guarded=False)
        outputs.append(dict(family=family, draw=draw, both_fit=both, arm=arm, replacements=changes,
                            fit_interactions=interactions if arm == 'earlier_refit' else 0,
                            approved=approved, audit_episodes=episodes, audit_interactions=audited, audit_raw_losses=risks,
                            fresh_raw_losses=losses, guarded_changes=guarded_changes, unguarded_changes=unguarded_changes,
                            oracle_gain_share=OPERATIONAL * (payoff - baseline) / width,
                            unguarded_oracle_gain_share=OPERATIONAL * (free_payoff - baseline) / width,
                            unguarded_raw_losses=free_losses))
    return outputs


def examine(work):
    family, shard, archive, selected = work
    return [item for row in registered_cases(design, ARMS, family, shard, archive)
            if row['regime'] == LAW and row['draw'] in selected for item in study(row, selected[row['draw']])]


def report(cache, diagnostic, output, workers):
    cache = read_json(cache)
    draws = {identity: index for index, identity in enumerate(design.DRAWS)}
    groups, chosen = defaultdict(list), defaultdict(dict)
    for row in read_csv(diagnostic):
        if row['law'] == LAW and row['arm'] == ARMS[-1] and row['active'] == row['recertified'] == 'True':
            draw = int(row['draw'])
            if draws[draw] // design.SHARDS[row['family']] in OFFSETS:
                groups[row['family'], row['fitted_both'] == 'True'].append(draw)
    for (family, both), assessed in sorted(groups.items()):
        for draw in Random(f'earlier-subset:{family}:{both}').sample(sorted(assessed), DRAWS):
            chosen[family, draws[draw] % design.SHARDS[family]][draw] = both
    tasks = [(family, shard, cache[f'context-repair-shard-{family}-{shard}'], sample)
             for (family, shard), sample in sorted(chosen.items())]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = [item for batch in pool.map(examine, tasks, chunksize=1) for item in batch]
    if len(rows) != 3 * 2 * DRAWS * 2:
        raise ValueError('the earlier refit must preserve the shared comparison cohort')
    write_csv(output, rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', required=True, type=Path)
    parser.add_argument('--diagnostic', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--workers', default=2, type=int)
    report(**vars(parser.parse_args()))
