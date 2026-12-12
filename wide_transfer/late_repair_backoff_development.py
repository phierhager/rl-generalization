"""Test whether a short, independently audited repair can use an exhausted fit budget."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from random import Random
from statistics import mean

from confirmatory.study import read_json, write_csv
from wide_transfer import history_repair_panel as design
from wide_transfer.anticipatory_probe_development import ASSESSMENTS, assessment
from wide_transfer.context_balanced_probes import protected_trial
from wide_transfer.context_repair_diagnostics import registered_cases
from wide_transfer.decision_guard import DecisionGuard, EvidenceEpisodes
from wide_transfer.decision_history import METHODS, probe_actions
from wide_transfer.disagreement_event_development import audit_policy
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.event_timed_repair import compile_program
from wide_transfer.feedback_role_guard import ROLE_TRIALS
from wide_transfer.guarded_transfer import OPERATIONAL, SCOPE_EPISODES
from wide_transfer.history_qualification import history_scope
from wide_transfer.history_repair_study import matrix, tuples
from wide_transfer.monitored_composition_evaluation import live_at
from wide_transfer.monitored_composition_transfer import TOTAL
from wide_transfer.relative_monitor_transfer import monitor_pair
from wide_transfer.transport_learner import CheckedTrials, Translated
from wide_transfer.triggered_audit_transfer import CLOCK, PHASES


LAWS = ('objective', 'observation', 'dynamics', 'aliased', 'misdirected')
SCREEN_RESETS, MINIMUM_LIFT = 6, .015


def recent_ticket(row):
    ledger = row['arms'][METHODS[-1]]
    budget, switch = ledger['budget'], row['switch']
    if budget is None or budget['status'] != 'fit_exhausted' or budget['start'] < switch:
        return None
    ticket = live_at(ledger['timeline'], switch - 1)
    initial = live_at(ledger['timeline'], ledger['initial_time'])
    if ticket is not None and ticket == initial:
        return tuples(ticket)
    return None


def screen(family, law, seed, policy, resets):
    world = design.Episodes(family, law, 0, f'screen:{seed}')
    try:
        checked = CheckedTrials(world)
        limit = resets * (world.interface.horizon + 1)
        values = []
        for _ in range(resets):
            protected_trial(checked, policy, world.baseline, limit)
            values.append(world.raw)
        if world.blocked:
            raise ValueError('the short repair attempted a command outside the protected catalogue')
        return values, world.spent
    finally:
        world.close()


def choose(family, law, seed, incumbent, program, interface, available):
    cap = interface.horizon + 1
    actions = probe_actions(interface)[1:]
    commands = Counter(command for _, default, branches in program[0] for command in (default, *(a for _, a in branches))
                       if command in actions)
    if not commands or available < (CLOCK[1] + 2 * len(actions)) * cap:
        return incumbent, None, 0
    old = max(sorted(commands), key=commands.get)
    resets = min(SCREEN_RESETS, (available - CLOCK[1] * cap) // (cap * len(actions)))
    original, charged = screen(family, law, seed, incumbent, resets)
    tested = []
    half = resets // 2
    for action in actions:
        if action == old:
            continue
        policy = DeadlineController(Translated(incumbent, {old: action, action: old}))
        values, spent = screen(family, law, seed, policy, resets)
        charged += spent
        differences = [value - baseline for value, baseline in zip(values, original, strict=True)]
        lift = min(mean(differences[:half]), mean(differences[half:]))
        if min(values) >= interface.fixed_retreat and lift >= MINIMUM_LIFT:
            tested.append((lift, action, policy))
    if tested:
        _, action, policy = max(tested, key=lambda details: details[0])
        return policy, (old, action), charged
    return incumbent, None, charged


def follow_lease(family, law, seed, reference, policy, allowance):
    """Charge complete monitoring pairs up to the remaining clock or first raw loss."""
    world = design.Episodes(family, law, 0, f'lease:{seed}')
    try:
        horizon, floor = world.interface.horizon, world.baseline
        checked = CheckedTrials(EvidenceEpisodes(world, world.read_before_action))
        fallback = DeadlineController(DecisionGuard(reference, reference, horizon, {}, True))
        roles, order = Random(f'lease-role:{seed}'), Random(f'lease-order:{seed}')
        pairs = live_episodes = 0
        while world.spent + 2 * (horizon + 1) <= allowance:
            live = roles.random() < OPERATIONAL
            _, value, _, _ = monitor_pair(checked, fallback, policy, order.getrandbits(1), lambda _: world.raw, floor)
            pairs += 1
            live_episodes += live
            if world.blocked:
                raise ValueError('monitoring attempted an action outside the protection interface')
            if value < floor:
                return pairs, live_episodes, 1, int(live)
        return pairs, live_episodes, 0, 0
    finally:
        world.close()


def evaluate(row, *, rescue=False, following_lease=False):
    family, law, draw = (row[key] for key in ('family', 'regime', 'draw'))
    ticket = recent_ticket(row)
    ledger = row['arms'][METHODS[-1]]
    start = ledger['budget']['start']
    seed = f'late-repair-backoff:{family}:{law}:{draw}'
    native = design.Episodes(family, law, 0, f'read:{seed}')
    try:
        interface = native.interface
        reference = DeadlineController(design.reference(native))
        incumbent = compile_program(reference, ticket[0], interface.horizon)
    finally:
        native.close()
    if TOTAL - start < CLOCK[1] * (interface.horizon + 1):
        raise ValueError('an admitted archived repair omitted a complete audit reserve')
    selected, mapping, charged = choose(family, law, seed, incumbent, ticket[0], interface, TOTAL - start)
    width = row['ceiling'] - row['baseline']['value']
    scope = partial(history_scope, role_key=lambda *_entry: None)
    results = []
    comparisons = [('reaudit_incumbent', incumbent, 0, start), ('screen_one_remapping', selected, charged, start)]
    if rescue:
        comparisons.append(('reaudit_after_exhaustion', incumbent, 0, ledger['budget']['finish']))
    for name, policy, before, beginning in comparisons:
        allowance = min(CLOCK[1], (TOTAL - beginning - before) // (interface.horizon + 1))
        approved, finish, audit_losses = False, beginning + before, 0
        gain, raw_losses = 0., 0
        if allowance > SCOPE_EPISODES + ROLE_TRIALS:
            native = design.Episodes(family, law, 0, f'audit:{seed}')
            try:
                guarded, approved, _, _, audit_losses = audit_policy(native, reference, policy, seed, scope, allowance=allowance)
                finish += native.spent
            finally:
                native.close()
            if finish > TOTAL:
                raise ValueError('the short repair exceeded its charged interaction allowance')
            gain, raw_losses = assessment(family, law, f'assess:{seed}', guarded, True, width)
        retain = following_lease and name == 'reaudit_after_exhaustion' and approved
        lease = follow_lease(family, law, seed, reference, guarded, TOTAL - finish) if retain else (0, 0, 0, 0)
        for phase, clock in zip(PHASES, row['clocks'], strict=True):
            released = approved and finish <= clock
            results.append(dict(family=family, law=law, draw=draw, arm=name, phase=phase, start=beginning,
                                fitted_stage=ledger['budget']['stage'], finish=finish, screen_interactions=before,
                                audit_losses=audit_losses, approved=approved, released=released,
                                mapping=mapping if name == 'screen_one_remapping' else None,
                                offered_gain=gain if released else 0., fresh_raw_losses=raw_losses if released else 0))
            if following_lease:
                results[-1].update(zip(('lease_pairs', 'lease_operational_episodes', 'lease_raw_loss',
                                       'lease_operational_raw_loss'), lease, strict=True))
    return results


def cohort(cache, rank):
    signed = read_json(cache)
    for job in matrix(design)['include']:
        family, shard = job['family'], job['shard']
        if not design.FAMILIES[family].qualified:
            continue
        metadata = signed[f'history-repair-shard-{family}-{shard}']
        eligible = Counter()
        for row in registered_cases(design, METHODS, family, shard, metadata):
            if row['regime'] in LAWS and recent_ticket(row) is not None:
                law = row['regime']
                if eligible[law] == rank:
                    yield row
                eligible[law] += 1


def report(cache, output, rank, rescue, following_lease=False):
    with ProcessPoolExecutor(max_workers=2) as pool:
        run = partial(evaluate, rescue=rescue or following_lease, following_lease=following_lease)
        rows = [row for bundle in pool.map(run, cohort(cache, rank), chunksize=1) for row in bundle]
    groups = defaultdict(list)
    for row in rows:
        groups[row['family'], row['law'], row['phase'], row['arm']].append(row)
    cells = []
    for (family, law, phase, arm), sample in sorted(groups.items()):
        cells.append(dict(family=family, law=law, phase=phase, arm=arm, draws=len(sample),
                          released=sum(row['released'] for row in sample), selected_mapping=sum(bool(row['mapping']) for row in sample),
                          fresh_assessments=ASSESSMENTS * sum(row['released'] for row in sample),
                          gain=mean(row['offered_gain'] for row in sample),
                          raw_losses=sum(row['fresh_raw_losses'] for row in sample),
                          screen_interactions=mean(row['screen_interactions'] for row in sample)))
        if following_lease:
            cells[-1].update({key: sum(row[key] for row in sample) for key in
                              ('lease_pairs', 'lease_operational_episodes', 'lease_raw_loss', 'lease_operational_raw_loss')})
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / 'draws.csv', rows)
    write_csv(output / 'cells.csv', cells)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--rank', type=int, default=0)
    parser.add_argument('--rescue', action='store_true')
    parser.add_argument('--following-lease', action='store_true')
    report(**vars(parser.parse_args()))
