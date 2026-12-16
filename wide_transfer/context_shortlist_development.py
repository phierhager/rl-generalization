"""Test whether a protected screen can concentrate later trials on needed contrasts."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer import history_repair_panel as design
from wide_transfer.anticipatory_probe_development import SHARDS
from wide_transfer.context_balanced_probes import (
    DISCOVERY_RESETS, ROUNDS, Assignment, Probe, cue_feature, discover_history, learned_rules, protected_trial, sample,
)
from wide_transfer.decision_history import METHODS, history_role, probe_actions
from wide_transfer.disagreement_event_development import audit_policy
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.event_timed_repair import compile_program
from wide_transfer.feedback_composition import cutoff
from wide_transfer.history_qualification import history_scope
from wide_transfer.history_repair_study import tuples
from wide_transfer.history_repair_tasks import command_for
from wide_transfer.monitored_composition_evaluation import live_at
from wide_transfer.monitored_stage_counts import verified_shard
from wide_transfer.protected_prefix_study import roster
from wide_transfer.repeated_response import RepeatedResponsePolicy
from wide_transfer.repeated_response_development import ASSESSMENTS, LAWS, assess
from wide_transfer.transport_learner import CheckedTrials


SCREEN_ROUNDS, CONFIRM_ROUNDS, MINIMUM_LIFT = 4, ROUNDS - 4, .015
DEFER = object()


def shortlist(records, signals, floor):
    groups = defaultdict(lambda: defaultdict(list))
    choices = {}
    for cue, rows in records.items():
        for readings, action, value, _fold in rows:
            groups[cue, cue_feature(readings, signals[cue])][action].append(value)
    for key, samples in groups.items():
        if not samples[None]:
            continue
        baseline = mean(samples[None])
        viable = {action: mean(values) - baseline for action, values in samples.items()
                  if action is not None and min(values) >= floor and mean(values) - baseline >= MINIMUM_LIFT}
        if viable:
            choices[key] = (None, *sorted(viable, key=lambda action: (-viable[action], action))[:2])
    return choices


class RestrictedBlocks(Assignment):
    """Draw from the same command catalogue wherever no eligible shortlist exists."""

    def __init__(self, cues, actions, signals, seed, selected):
        super().__init__(cues, actions, signals, seed, True)
        self.selected = selected

    def draw(self, cue, assigned, fold, history):
        feature = cue_feature(history, self.signals[cue])
        candidates = self.balance[cue, feature, fold]
        if not candidates:
            candidates.extend(self.selected.get((cue, feature), self.actions))
            self.allocation.shuffle(candidates)
        return candidates.pop()


class WaitingBlocks(RestrictedBlocks):
    """Defer a visit after its context fills a quota and another context needs trials."""

    def __init__(self, cues, actions, signals, seed, selected):
        super().__init__(cues, actions, signals, seed, selected)
        self.visits = Counter()

    def draw(self, cue, assigned, fold, history):
        feature = cue_feature(history, self.signals[cue])
        known = self.selected.get((cue, feature), self.actions)
        key = cue, feature, fold
        if self.visits[key] >= 2 * len(known) and any(
                other == cue and token != feature and self.visits[other, token, fold] < 2 * len(commands)
                for (other, token), commands in self.selected.items()):
            return DEFER
        self.visits[key] += 1
        return super().draw(cue, assigned, fold, history)


class WaitingProbe(Probe):
    def __init__(self, base, horizon, start, cue, draw):
        super().__init__(base, horizon, start, cue, draw)
        self.skipped = 0

    def action(self, context, remaining, abort=False):
        if abort:
            return self.fallback
        if self.history is None and context.observation == self.cue and self.available(context):
            command = self.draw(context.history)
            if command is DEFER:
                self.skipped += 1
            else:
                self.history, self.command = context.history, command
                if command is not None:
                    return command
        return self.base.action(context.base, remaining)


def confirm(world, base, start, cues, signals, seed, selected, waiting):
    checked = CheckedTrials(world)
    horizon, floor = checked.interface.horizon, checked.interface.fixed_retreat
    actions = probe_actions(checked.interface)
    limit = len(cues) * len(actions) * CONFIRM_ROUNDS * (horizon + 1)
    allocation, controller = (WaitingBlocks, WaitingProbe) if waiting else (RestrictedBlocks, Probe)
    assignment = allocation(cues, actions, signals, seed, selected)
    logs, counts = defaultdict(list), Counter()
    deferrals = successful_waits = 0
    for cue, assigned, fold in assignment.schedule(CONFIRM_ROUNDS):
        draw = partial(assignment.draw, cue, assigned, fold)
        probe = controller(base, horizon, start, cue, draw)
        protected_trial(checked, DeadlineController(probe), floor, limit)
        counts[cue] += 1
        if probe.history is not None:
            logs[cue].append((probe.history, probe.command, world.raw, fold))
        if waiting:
            deferrals += probe.skipped
            successful_waits += probe.skipped > 0 and probe.history is not None
    if world.blocked:
        raise ValueError('a shortlisted command exceeded the protected catalogue')
    return logs, counts, world.spent, deferrals, successful_waits


def evaluate(source, *, waiting=False):
    family, law, draw = (source[key] for key in ('family', 'regime', 'draw'))
    ledger = source['arms'][METHODS[-1]]
    repair, clock = ledger['repair'], source['clocks'][-1]
    if not (repair and repair['approved'] and source['switch'] <= repair['start'] <= repair['finish'] <= clock
            and live_at(ledger['timeline'], clock) == live_at(ledger['timeline'], repair['finish'])):
        return []
    parent = tuples(repair['parent'])
    seed = f'shortlist-development:{family}:{law}:{draw}'
    width = source['ceiling'] - source['baseline']['value']
    native = design.Episodes(family, law, 0, f'discover:{seed}')
    try:
        horizon, floor, task = native.interface.horizon, native.baseline, native.task
        commands = probe_actions(native.interface)
        reference = DeadlineController(design.reference(native))
        base = compile_program(reference, parent, horizon) if parent is not None else reference
        start = cutoff(parent) if parent is not None else 0
        cues, signals, _, _ = discover_history(native, base, start, lambda _trial: native.raw,
                                                DISCOVERY_RESETS * (horizon + 1))
        discovery_cost = native.spent
    finally:
        native.close()
    native = design.Episodes(family, law, 0, f'screen:{seed}')
    try:
        limit = SCREEN_ROUNDS * len(cues) * len(commands) * (horizon + 1)
        screen, screen_counts, _ = sample(native, base, start, cues, signals, seed, lambda _trial: native.raw,
                                          limit, stratified=True, rounds=SCREEN_ROUNDS)
        proposed = shortlist(screen, signals, floor)
        screen_cost = native.spent
    finally:
        native.close()

    rows, trials = [], {}
    scope = partial(history_scope, role_key=history_role)
    comparisons = [('all_commands', {}), ('all_commands_full_fit', {}), ('shortlisted', proposed)]
    if waiting:
        comparisons.append(('wait_for_context', proposed))
    for mode, selected in comparisons:
        choose_wait = mode == 'wait_for_context'
        allocation = bool(selected), choose_wait
        if allocation not in trials:
            native = design.Episodes(family, law, 0, f'confirm:{seed}')
            try:
                trials[allocation] = confirm(native, base, start, cues, signals, seed, selected, choose_wait)
            finally:
                native.close()
        records, counts, charge, deferrals, successful_waits = trials[allocation]
        if mode == 'all_commands_full_fit':
            records = {cue: [*screen.get(cue, ()), *records.get(cue, ())] for cue in cues if cue in screen or cue in records}
            counts = screen_counts + counts
        rules, _ = learned_rules(records, counts, signals, floor)
        required = {pulse: command_for(direction) for direction, pulse in enumerate(task.pulse_tokens)}
        correct = set()
        if task.ready_token in rules:
            feature, actions = rules[task.ready_token]
            for history, _, _, _ in records[task.ready_token]:
                pulse = cue_feature(history, required)
                if pulse is not None and actions.get(feature(history)) == required[pulse]:
                    correct.add(pulse)
        policy = DeadlineController(RepeatedResponsePolicy(base, horizon, start, rules))
        unguarded, unguarded_losses, _ = assess(family, law, f'assess:{seed}', policy, False, width)
        native = design.Episodes(family, law, 0, f'audit:{seed}')
        try:
            guarded, approved, _, audit_charge, audit_losses = audit_policy(native, reference, policy, seed, scope)
        finally:
            native.close()
        gain, raw_losses, third = assess(family, law, f'assess:{seed}', guarded, True, width)
        rows.append(dict(family=family, law=law, draw=draw, mode=mode, parent=parent is not None,
                         both_responses=correct == set(required),
                         shortlists=len(selected), shortlist_entries=tuple(selected.items()),
                         fit_interactions=discovery_cost + screen_cost + charge, audit_interactions=audit_charge,
                         audit_losses=audit_losses, approved=approved, raw_losses=raw_losses if approved else 0,
                         released_gain=gain if approved else 0., three_responses=third if approved else 0,
                         unguarded_gain=unguarded, unguarded_losses=unguarded_losses))
        if waiting:
            rows[-1].update(deferrals=deferrals, successful_waits=successful_waits)
    return rows


def cases(source, cohort):
    seal = design.lock()
    for family, spec in design.FAMILIES.items():
        if not spec.qualified:
            continue
        for shard in range(SHARDS):
            target = design.DRAWS[shard + cohort * design.SHARDS[family]]
            expected = set(roster(design, family, shard))
            _, rows = verified_shard(source / f'{family}-{shard}.jsonl.gz', seal)
            for row in rows:
                identity = row['family'], row['regime'], row['draw']
                expected.remove(identity)
                if identity[1] in LAWS and identity[2] == target:
                    yield row
            if expected:
                raise ValueError('a disclosed source shard omitted original outcomes')


def report(source, output, cohort, waiting):
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows = [row for batch in pool.map(partial(evaluate, waiting=waiting), cases(source, cohort)) for row in batch]
    cells = []
    for family, law, mode in sorted({(row['family'], row['law'], row['mode']) for row in rows}):
        group = [row for row in rows if (row['family'], row['law'], row['mode']) == (family, law, mode)]
        cells.append(dict(family=family, law=law, mode=mode, eligible=len(group),
                          approvals=sum(row['approved'] for row in group),
                          both_responses=sum(row['both_responses'] for row in group),
                          shortlisted_contexts=sum(row['shortlists'] for row in group),
                          fresh_released=ASSESSMENTS * sum(row['approved'] for row in group),
                          raw_losses=sum(row['raw_losses'] for row in group),
                          audit_losses=sum(row['audit_losses'] for row in group),
                          unguarded_gain=mean(row['unguarded_gain'] for row in group),
                          released_gain=mean(row['released_gain'] for row in group),
                          fit_interactions=mean(row['fit_interactions'] for row in group)))
        if waiting:
            cells[-1].update(deferrals=sum(row['deferrals'] for row in group),
                             successful_waits=sum(row['successful_waits'] for row in group))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / 'draws.csv', rows)
    write_csv(output / 'cells.csv', cells)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--cohort', default=41, type=int)
    parser.add_argument('--waiting', action='store_true')
    report(**vars(parser.parse_args()))
