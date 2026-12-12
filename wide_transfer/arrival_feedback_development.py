"""Fit a moved decision using the already fitted recurring policy as its continuation."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer import history_repair_panel as design
from wide_transfer.anticipatory_probe_development import SHARDS
from wide_transfer.compose_decisions_transfer import controller as fixed_controller
from wide_transfer.context_balanced_probes import DISCOVERY_RESETS, ROUNDS, discover_history, learned_rules, sample
from wide_transfer.core import episode
from wide_transfer.decision_history import METHODS, history_role, probe_actions
from wide_transfer.disagreement_event_development import audit_policy
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.event_timed_repair import EVENT, EventDecision, compile_program, nominate, search_window
from wide_transfer.feedback_composition import cutoff
from wide_transfer.history_qualification import history_scope
from wide_transfer.history_repair_study import tuples
from wide_transfer.monitored_composition_evaluation import live_at
from wide_transfer.monitored_stage_counts import verified_shard
from wide_transfer.protected_prefix_study import roster
from wide_transfer.repeated_response import RepeatedResponsePolicy
from wide_transfer.repeated_response_development import ASSESSMENTS, assess
from wide_transfer.transport_learner import CheckedTrials


LAWS = ('dynamics', 'misdirected')
SCREEN_RESETS, MINIMUM_LIFT = 8, .015


class Arrival(EventDecision):
    """Execute one of the supported entry or exit responses at its first occurrence."""

    def __init__(self, reference, plan, span, actions, horizon):
        super().__init__(reference, plan, (EVENT, *span, *next(iter(actions))), horizon)
        self.actions = actions

    def trigger(self, context):
        if (context.used or not self.first <= context.age <= self.last or context.previous is None
                or context.previous == context.observation):
            return None
        for entry in (('enter', context.observation), ('leave', context.previous)):
            if entry in self.actions:
                return entry
        return None

    def matches(self, context):
        return self.trigger(context) is not None

    def replacement(self, context, remaining):
        entry = self.trigger(context)
        if entry is not None:
            action = self.actions[entry]
            if action != self.reference.action(context.reference, remaining):
                return action
        return None


def role(proposal, context, action, evidence):
    repeated = history_role(proposal, context, action, evidence)
    if repeated is not None:
        return repeated
    arrival = proposal.base.base.base
    if isinstance(arrival, Arrival):
        entry = arrival.trigger(context.base)
        proposed = arrival.replacement(context.base, proposal.base.horizon - context.age)
        if entry is not None and proposed == action:
            return entry, action, evidence, context.last_command
    return None


def resets(family, law, seed, policy, total):
    native = design.Episodes(family, law, 0, seed)
    try:
        checked = CheckedTrials(native)
        values, paths = [], []
        for _ in range(total):
            trial = episode(checked, checked.spent + native.interface.horizon + 1, policy)
            if native.blocked or trial.returned < native.baseline:
                raise ValueError('an arrival comparison escaped the protected envelope')
            values.append(native.raw)
            paths.append((trial.observation, *(step[2].observation for step in trial.trace[:-1])))
        return values, paths, native.spent
    finally:
        native.close()


def rank(family, law, seed, reference, parent, rules, cap, floor, interface):
    horizon = interface.horizon
    span = search_window((parent[0], None), horizon)
    if span is None:
        return {}, 0
    earlier = DeadlineController(fixed_controller(reference, parent[0][:-1]))
    _, paths, charge = resets(family, law, f'arrival-discover:{seed}', earlier, DISCOVERY_RESETS)
    entries = nominate(paths, span, parent[0][-1][0])
    if not entries:
        return {}, charge

    def policy(actions):
        base = DeadlineController(Arrival(reference, parent[0], span, actions, horizon)) if actions else cap
        return DeadlineController(RepeatedResponsePolicy(base, horizon, cutoff(parent), rules))

    def evidence(actions):
        return resets(family, law, f'arrival-fit:{seed}', policy(actions), 2 * SCREEN_RESETS)

    def lift(values, original):
        differences = [value - old for value, old in zip(values, original, strict=True)]
        return min(mean(differences[:SCREEN_RESETS]), mean(differences[SCREEN_RESETS:]))

    original, _, spent = evidence({})
    charge += spent
    tested = []
    for entry, action in product(entries, probe_actions(interface)[1:]):
        actions = {entry: action}
        values, _, spent = evidence(actions)
        charge += spent
        difference = lift(values, original)
        if min(values) >= floor and difference >= MINIMUM_LIFT:
            tested.append((difference, entry, action))
    tested.sort(key=lambda item: -item[0])
    if not tested:
        return {}, charge
    _, entry, command = tested[0]
    best = {entry: command}
    for _, other, action in tested[1:]:
        if other == entry:
            continue
        combined = best.copy()
        combined[other] = action
        values, _, spent = evidence(combined)
        charge += spent
        if min(values) >= floor and lift(values, original) >= tested[0][0]:
            best = combined
        break
    return best, charge


def evaluate(source):
    family, law, draw = (source[key] for key in ('family', 'regime', 'draw'))
    ledger = source['arms'][METHODS[-1]]
    repair, clock = ledger['repair'], source['clocks'][-1]
    if not (repair and repair['parent'] and repair['approved'] and source['switch'] <= repair['start'] <= repair['finish'] <= clock
            and live_at(ledger['timeline'], clock) == live_at(ledger['timeline'], repair['finish'])):
        return []
    seed = f'arrival-feedback-development:{family}:{law}:{draw}'
    parent = tuples(repair['parent'])
    width = source['ceiling'] - source['baseline']['value']
    world = design.Episodes(family, law, 0, f'discover:{seed}')
    try:
        interface, floor = world.interface, world.baseline
        horizon = interface.horizon
        reference = DeadlineController(design.reference(world))
        base = compile_program(reference, parent, horizon)
        start = cutoff(parent)
        cues, features, _, _ = discover_history(world, base, start, lambda _trial: world.raw,
                                                DISCOVERY_RESETS * (horizon + 1))
        estimated = world.spent
    finally:
        world.close()
    world = design.Episodes(family, law, 0, f'fit:{seed}')
    try:
        limit = ROUNDS * len(cues) * len(probe_actions(interface)) * (horizon + 1)
        records, counts, _ = sample(world, base, start, cues, features, seed, lambda _trial: world.raw,
                                    limit, stratified=True)
        rules, _ = learned_rules(records, counts, features, floor)
        estimated += world.spent
    finally:
        world.close()

    selected, charge = rank(family, law, seed, reference, parent, rules, base, floor, interface)
    span = search_window((parent[0], None), horizon)
    scope = partial(history_scope, role_key=role)
    rows = []
    for treatment in (False, True):
        incumbent = DeadlineController(Arrival(reference, parent[0], span, selected, horizon)) if treatment and selected else base
        policy = DeadlineController(RepeatedResponsePolicy(incumbent, horizon, start, rules))
        ungated, unguarded_losses, _ = assess(family, law, f'assess:{seed}', policy, False, width)
        test = design.Episodes(family, law, 0, f'audit:{seed}')
        try:
            guarded, approved, _, audit_charge, audit_losses = audit_policy(test, reference, policy, seed, scope)
        finally:
            test.close()
        gain, raw_losses, third = assess(family, law, f'assess:{seed}', guarded, True, width)
        rows.append(dict(family=family, law=law, draw=draw, treatment=treatment, selected=tuple(selected.items()),
                         fit_interactions=estimated, arrival_interactions=charge, audit_interactions=audit_charge,
                         audit_losses=audit_losses, approved=approved, raw_losses=raw_losses if approved else 0,
                         released_gain=gain if approved else 0., three_responses=third if approved else 0,
                         unguarded_gain=ungated, unguarded_losses=unguarded_losses))
    return rows


def cases(source):
    seal = design.lock()
    for family, spec in design.FAMILIES.items():
        if not spec.qualified:
            continue
        for shard in range(SHARDS):
            target = design.DRAWS[shard + 38 * design.SHARDS[family]]
            expected = set(roster(design, family, shard))
            _, rows = verified_shard(source / f'{family}-{shard}.jsonl.gz', seal)
            for row in rows:
                identity = row['family'], row['regime'], row['draw']
                expected.remove(identity)
                if identity[1] in LAWS and identity[2] == target:
                    yield row
            if expected:
                raise ValueError('a disclosed source shard omitted original outcomes')


def report(source, output):
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows = [row for batch in pool.map(evaluate, cases(source)) for row in batch]
    cells = []
    for family, law, mode in sorted({(row['family'], row['law'], row['treatment']) for row in rows}):
        group = [row for row in rows if (row['family'], row['law'], row['treatment']) == (family, law, mode)]
        cells.append(dict(family=family, law=law, treatment=mode, eligible=len(group),
                          nominated=sum(bool(row['selected']) for row in group),
                          approvals=sum(row['approved'] for row in group),
                          fresh_released=ASSESSMENTS * sum(row['approved'] for row in group),
                          raw_losses=sum(row['raw_losses'] for row in group),
                          audit_losses=sum(row['audit_losses'] for row in group),
                          unguarded_gain=mean(row['unguarded_gain'] for row in group),
                          released_gain=mean(row['released_gain'] for row in group),
                          arrival_interactions=mean(row['arrival_interactions'] for row in group)))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / 'draws.csv', rows)
    write_csv(output / 'cells.csv', cells)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    report(**vars(parser.parse_args()))
