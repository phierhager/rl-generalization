"""Learn a delayed observation-to-command relation in disclosed environments."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer import protected_prefix_panel as design
from wide_transfer.core import episode
from wide_transfer.decision_guard import DecisionGuard, EvidenceEpisodes
from wide_transfer.decision_switch_audit import changed_decision
from wide_transfer.disagreement_event_development import audit_policy, event_policy
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.feedback_role_guard import MINIMUM_ADDITIONAL, ROLE_TRIALS
from wide_transfer.feedback_role_scope import RoleGuard, Scope
from wide_transfer.guarded_transfer import OPERATIONAL, SCOPE_EPISODES, SCOPE_REPEATS
from wide_transfer.monitored_composition_evaluation import live_at
from wide_transfer.monitored_stage_counts import verified_shard
from wide_transfer.protected_prefix_study import roster
from wide_transfer.protected_prefix_transfer import ARMS
from wide_transfer.scope_monitor_tasks import KEEP, REVERSE, SECURE
from wide_transfer.transport_learner import CheckedTrials


READY, PULSES = 13, (14, 15)
MEMORY, FIT_RESETS, ASSESSMENT_RESETS, SHARDS = 3, 48, 32, 12
METHODS = ('immediate_reading', 'learned_history', 'fixed_witness')
HISTORY_SCOPE = 'history_role_scope'
LAWS = ('dynamics', 'misdirected')


class Episodes(design.Episodes):
    """Expose the direction two or three steps before an identical readiness signal."""

    def __init__(self, family, law, seed, pulses):
        super().__init__(family, law, 0, seed)
        self.pulses = pulses

    def reset(self):
        first = super().reset()
        early, late = self.task.feedback_times
        self.task.feedback_times = early, max(early + MEMORY + 1, late)
        self.readouts = {time - self.task.rng.randrange(2, MEMORY + 1): self.pulses[direction]
                         for time, direction in zip(self.task.feedback_times, self.task.feedback_directions, strict=True)}
        return first

    def step(self, command):
        executed, outcome = super().step(command)
        if outcome.done:
            return executed, outcome
        age = self.task.age
        token = READY if age in self.task.feedback_times else self.readouts.get(age, outcome.observation)
        return executed, outcome._replace(observation=token)


class Response:
    """Preserve the base controller and query a rule at a readiness observation."""

    def __init__(self, base, rule, first_only=False):
        self.base, self.rule, self.first_only = base, rule, first_only
        self.fallback, self.representation = base.fallback, self
        self.guards, self.table = {}, {}

    def start(self, observation):
        return self.base.representation.start(observation), (), observation, False, None

    def action(self, context, remaining, abort=False):
        if abort:
            return self.fallback
        state, history, observation, acted, _ = context
        if observation == READY and (not self.first_only or not acted):
            command = self.rule(history, remaining)
            if command is not None:
                return command
        return self.base.action(state, remaining)

    def advance(self, context, action, next_observation):
        state, history, observation, acted, last = context
        return (self.base.representation.advance(state, action, next_observation),
                (*history, observation)[-MEMORY:], next_observation, acted or observation == READY,
                action if observation == READY else last)


class ContextRule:
    def __init__(self, feature, commands):
        self.feature, self.commands = feature, commands

    def __call__(self, history, _remaining):
        return self.commands.get(self.feature(history))


def history_key(proposal, context, action, reading):
    _, history, observation, _, last = context
    if observation != READY:
        return None
    rule = proposal.base.rule
    feature = rule.feature(history)
    if rule.commands.get(feature) == action:
        return feature, action, reading, last
    return None


class HistoryRoleGuard(RoleGuard):
    """Permit a checked response role while retaining adverse exact-time evidence."""

    def __init__(self, reference, proposal, horizon, known, share_roles, role_key):
        super().__init__(reference, proposal, horizon, known, share_roles)
        self.role_key = role_key

    def choice(self, context):
        action, checked, withdrawn = DecisionGuard.choice(self, context)
        if not self.share_roles or not withdrawn or context.withdrawn:
            return action, checked, withdrawn
        proposed = self.proposal.action(context.proposal, context.remaining)
        exact = context.remaining, proposed, context.evidence
        role = self.role_key(self.proposal, context.proposal, proposed, context.evidence)
        if exact not in self.known.vetoed and role in self.known.roles:
            return proposed, True, False
        return action, checked, withdrawn


def response_keys(trial, reference, candidate, role_key):
    observation, reading = trial.observation
    base = reference.representation.start(observation)
    state = candidate.representation.start(observation)
    times, roles = set(), set()
    for remaining, action, outcome in trial.trace:
        if reading is not None and action != reference.action(base, remaining):
            times.add((remaining, action, reading))
            role = role_key(candidate, state, action, reading)
            if role is not None:
                roles.add(role)
        observation, reading = outcome.observation
        base = reference.representation.advance(base, action, observation)
        state = candidate.representation.advance(state, action, observation)
    return times, roles


def history_scope(augmented, reference, candidate, horizon, floor, score, role_key=history_key):
    checked = CheckedTrials(augmented)
    visible = DeadlineController(DecisionGuard(candidate, candidate, horizon, {}, True))
    times, roles, veto_times, veto_roles = Counter(), Counter(), set(), set()
    for _ in range(SCOPE_EPISODES):
        trial = episode(checked, checked.spent + horizon + 1, visible)
        exact, portable = response_keys(trial, reference, candidate, role_key)
        if score(trial) < floor:
            veto_times.update(exact)
            veto_roles.update(portable)
        else:
            times.update(exact)
            roles.update(portable)
    observed = Scope(frozenset(key for key, count in times.items() if count >= SCOPE_REPEATS and key not in veto_times),
                     frozenset(key for key, count in roles.items() if count >= SCOPE_REPEATS and key not in veto_roles),
                     frozenset(veto_times))
    strict = DeadlineController(HistoryRoleGuard(reference, candidate, horizon, observed, False, role_key))
    if not observed.roles:
        return strict
    shared = DeadlineController(HistoryRoleGuard(reference, candidate, horizon, observed, True, role_key))
    world = augmented.environment
    world.set_challenge(True)
    try:
        outcomes = []
        for _ in range(ROLE_TRIALS):
            trial = episode(checked, checked.spent + horizon + 1, shared)
            outcomes.append((score(trial), changed_decision(trial, strict)))
    finally:
        world.set_challenge(False)
    additional = sum(different for _, different in outcomes)
    return shared if additional >= MINIMUM_ADDITIONAL and min(value for value, _ in outcomes) >= floor else strict


def training(world, base, seed):
    """Randomize the first observed response and keep the complete raw outcome."""
    rng = Random(f'delayed-reading:{seed}')
    commands = sorted(set(world.interface.protected) - {world.interface.fallback})
    examples, frequencies = [], Counter()
    checked = CheckedTrials(world)
    horizon = world.interface.horizon
    for _ in range(FIT_RESETS // len(commands)):
        order = commands.copy()
        rng.shuffle(order)
        for action in order:
            policy = DeadlineController(Response(base, lambda history, remaining: action, first_only=True))
            trial = episode(checked, checked.spent + horizon + 1, policy)
            if world.blocked or trial.returned < world.baseline:
                raise ValueError('a history probe escaped the verified protection interface')
            reading = (trial.observation, *(outcome.observation for _, _, outcome in trial.trace[:-1]))
            frequencies.update(reading)
            if READY in reading:
                age = reading.index(READY)
                examples.append((reading[max(0, age - MEMORY):age], action, world.raw))
    return examples, frequencies


def hold_reference(world):
    policy = design.reference(world)
    hold = policy.table[(1,)]
    policy.table.update({(token,): hold for token in (READY, *PULSES)})
    return DeadlineController(policy)


def fit(examples, context, floor):
    cells = defaultdict(lambda: defaultdict(lambda: ([], [])))
    for index, (history, action, value) in enumerate(examples):
        cells[context(history)][action][index % 2].append(value)
    score, commands = 0., {}
    for key, outcomes in cells.items():
        control = outcomes.get(KEEP, ((), ()))
        if min(map(len, control)) < 2:
            continue
        eligible = {}
        for action, samples in outcomes.items():
            if action == KEEP or min(map(len, samples)) < 2 or min(map(min, samples)) < floor:
                continue
            gain = min(mean(left) - mean(right) for left, right in zip(samples, control, strict=True))
            if gain >= .02:
                eligible[action] = gain
        if eligible:
            winner = max(eligible, key=eligible.get)
            commands[key] = winner
            count = sum(sum(map(len, samples)) for samples in outcomes.values())
            score += eligible[winner] * count / len(examples)
    return score, ContextRule(context, commands), len(commands)


def assess(family, law, seed, pulses, policy, guarded, width):
    world = Episodes(family, law, f'delayed-assessment:{seed}', pulses)
    try:
        environment = EvidenceEpisodes(world, world.read_before_action) if guarded else world
        checked = CheckedTrials(environment)
        cap, output = world.interface.horizon + 1, []
        for _ in range(ASSESSMENT_RESETS):
            trial = episode(checked, checked.spent + cap, policy)
            if world.blocked or trial.returned < world.baseline:
                raise ValueError('the delayed reading assessment left the verified interface')
            output.append(world.raw)
        return (mean(output) - world.baseline) * OPERATIONAL / width, sum(value < world.baseline for value in output)
    finally:
        world.close()


def evaluate(request):
    row, share_history = request
    arms = (*METHODS, HISTORY_SCOPE) if share_history else METHODS
    family, law, draw = row['family'], row['regime'], row['draw']
    outcome = row['arms'][ARMS[2]]
    repair, clock = outcome['repair'], row['clocks'][1]
    lease = live_at(outcome['timeline'], clock)
    eligible = (lease is not None and repair is not None and repair['parent'] is not None and repair['approved']
                and row['switch'] <= repair['start'] <= repair['finish'] <= clock
                and lease == live_at(outcome['timeline'], repair['finish']))
    if not eligible:
        return [dict(family=family, law=law, draw=draw, method=method, eligible=False) for method in arms]
    seed = f'archived-delayed-reading:{family}:{law}:{draw}'
    pulses = PULSES if Random(seed).getrandbits(1) else PULSES[::-1]
    width = row['ceiling'] - row['baseline']['value']
    world = Episodes(family, law, f'delayed-training:{seed}', pulses)
    try:
        horizon, floor = world.interface.horizon, world.baseline
        reference = hold_reference(world)
        base = event_policy(reference, repair['parent'], horizon, None)
        examples, frequencies = training(world, base, seed)
        native_limit = world.task.limit if examples else horizon - 1
        last_risky_response = min(world.task.slots[-1] + 18, native_limit - 4)
    finally:
        world.close()

    def rare(history):
        return min(history, key=lambda token: (frequencies[token], token)) if history else None

    immediate = fit(examples, lambda history: None, floor)
    features = [(f'lag_{lag}', lambda history, lag=lag: history[-lag] if len(history) >= lag else None)
                for lag in range(1, MEMORY + 1)]
    features.insert(0, ('uncommon_reading', rare))
    fitted = max(((key, fit(examples, feature, floor)) for key, feature in features), key=lambda item: item[1][0])

    def fixed(history, remaining):
        if law == 'misdirected' and horizon - remaining == last_risky_response:
            return None
        mapping = dict(zip(pulses, (SECURE, REVERSE), strict=True))
        for token in reversed(history):
            if token in mapping:
                return mapping[token]
        return None

    methods = (('immediate', immediate), fitted, ('fixed_witness', (0., fixed, 2)))
    if share_history:
        methods = (*methods, fitted)
    cells = []
    for method, (feature, (_, rule, supported)) in zip(arms, methods, strict=True):
        policy = DeadlineController(Response(base, rule))
        gain, proposal_losses = assess(family, law, seed, pulses, policy, False, width)
        cell = dict(family=family, law=law, draw=draw, method=method, eligible=True, feature=feature,
                    supported=supported, examples=len(examples), unguarded_gain=gain, unguarded_losses=proposal_losses)
        if method != 'fixed_witness':
            audit_world = Episodes(family, law, f'delayed-audit:{seed}', pulses)
            try:
                if method == HISTORY_SCOPE:
                    guarded, approved, _, charge, losses = audit_policy(audit_world, reference, policy, seed, history_scope)
                else:
                    guarded, approved, _, charge, losses = audit_policy(audit_world, reference, policy, seed)
            finally:
                audit_world.close()
            value, assessed_losses = assess(family, law, seed, pulses, guarded, True, width)
            cell.update(approved=approved, audit_interactions=charge, audit_losses=losses,
                        released_gain=value if approved else 0., released_losses=assessed_losses if approved else 0)
        cells.append(cell)
    return cells


def cases(source, share_history):
    seal = design.lock()
    for family, spec in design.FAMILIES.items():
        if not spec.qualified:
            continue
        for shard in range(SHARDS):
            target = design.DRAWS[shard + (10 + share_history) * design.SHARDS[family]]
            expected = set(roster(design, family, shard))
            path = source / f'{family}-{shard}.jsonl.gz'
            _, rows = verified_shard(path, seal)
            for row in rows:
                identity = row['family'], row['regime'], row['draw']
                expected.remove(identity)
                if identity[1] in LAWS and identity[2] == target:
                    yield row, share_history
            if expected:
                raise ValueError(f'the original shard omitted registered identities in {path.name}')


def report(source, output, history_roles):
    methods = (*METHODS, HISTORY_SCOPE) if history_roles else METHODS
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = [row for group in pool.map(evaluate, cases(source, history_roles), chunksize=1) for row in group]
    cells = []
    for family, spec in design.FAMILIES.items():
        if not spec.qualified:
            continue
        for law, method in product(LAWS, methods):
            group = [row for row in rows if (row['family'], row['law'], row['method']) == (family, law, method)]
            if len(group) != SHARDS:
                raise ValueError('the diagnostic omitted a disclosed identity')
            sample = [row for row in group if row['eligible']]
            chosen = Counter(row['feature'] for row in sample)
            data = dict(family=family, law=law, method=method, draws=len(group), eligible=len(sample),
                        unguarded_gain=mean(row['unguarded_gain'] for row in sample),
                        unguarded_losses=sum(row['unguarded_losses'] for row in sample),
                        supported_contexts=mean(row['supported'] for row in sample), **chosen)
            if method != 'fixed_witness':
                data.update(approved=sum(row['approved'] for row in sample),
                            released_gain=mean(row['released_gain'] for row in sample),
                            released_losses=sum(row['released_losses'] for row in sample))
            cells.append(data)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / 'draws.csv', rows)
    write_csv(output / 'cells.csv', cells)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--history-roles', action='store_true')
    report(**vars(parser.parse_args()))
