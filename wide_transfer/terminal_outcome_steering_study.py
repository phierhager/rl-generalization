"""Test directed coverage of an unknown terminal objective on fresh protected draws."""

from hashlib import sha256
from itertools import product
from random import Random
from statistics import mean
from types import SimpleNamespace
from unittest.mock import patch

from wide_transfer import circular_field_feedback_study as geometry
from wide_transfer import persistent_report_external_panel as previous
from wide_transfer import ready_set_composition_study as displacement
from wide_transfer import revisit_reference_study as scorer
from wide_transfer import source_geometry_external_panel as external
from wide_transfer import terminal_outcome_steering as method
from wide_transfer.local_effect_composition_study import bounded_lower
from wide_transfer.study import upper_binomial
from wide_transfer.verify import ROOT


base, entry, cli, harness = geometry.base, geometry.entry, geometry.cli, geometry.harness
RANDOM, REPLACEMENT, DISTINCT = 'nonrepeating_commands', 'sampled_targets', 'distinct_targets'
ARMS = RANDOM, REPLACEMENT, DISTINCT
TAG = 'checked_terminal_steering'
RESERVE, SWITCHBOARD, REFUSAL, PARITY = external.tasks.RESERVE, external.tasks.SWITCHBOARD, external.REFUSAL, previous.tasks.PARITY
FAMILIES = {RESERVE: external, SWITCHBOARD: external, PARITY: previous, REFUSAL: external}
PRIMARY_LAWS = 'stationary', 'dynamics', 'objective', 'actions'
SHARDS = geometry.SHARDS
DRAWS, ENGINEERING = tuple(range(2033400, 2033912)), 2033399
LOCK = ROOT/'wide_transfer/terminal-outcome-steering-lock.json'
SOURCES = (
    'WIDE_TRANSFER_TERMINAL_OUTCOME_STEERING.md', '.github/workflows/wide-transfer-terminal-outcome-steering.yml',
    'wide_transfer/terminal_outcome_steering.py', 'wide_transfer/terminal_outcome_steering_study.py',
    'wide_transfer/source-geometry-external-lock.json', 'wide_transfer/source-geometry-external-panel-verdict.json',
    'wide_transfer/reserve_probe_probability.py', 'wide_transfer/ready_set_composition_study.py',
)


def laws(family):
    return FAMILIES[family].regimes(family)


def episodes(family, law, switch, seed):
    return FAMILIES[family].Episodes(family, law, switch, seed)


def reference(world):
    return base.Reference(FAMILIES[world.family].reference(world),
                          lambda observation: observation[0] if isinstance(observation, tuple) else observation)


def ceiling(family, law):
    return FAMILIES[family].ceiling(family, law)


SERVICE = SimpleNamespace(Episodes=episodes, reference=reference, ceiling=ceiling)


def restore(reference_policy, horizon, rules, *, evidence=False):
    tag, _, model = rules[0][0]
    if tag == base.TAG:
        return base.restore(reference_policy, horizon, rules, evidence=evidence)
    if tag != TAG:
        raise ValueError('terminal steering requires a checked policy')
    return base.DeadlineController(method.Policy(reference_policy, model, evidence))


def scout(world, cap, seed):
    records = []
    original_reset = base.authenticated_reset

    def capture(*args, **kwargs):
        trial, raw, charge, valid = original_reset(*args, **kwargs)
        if valid and raw >= world.baseline:
            readings = (trial.observation[0], *(outcome.observation[0] for _, _, outcome in trial.trace))
            history = tuple((age, readings[age], command, readings[age + 1])
                            for age, (_, command, _) in enumerate(trial.trace))
            records.append((history, raw, charge))
        return trial, raw, charge, valid

    with patch.multiple(base, RESETS=method.SCOUTS, authenticated_reset=capture):
        tables, proof = base.candidates(world, cap, seed)
    if len(records) != method.SCOUTS:
        return None, None, (), frozenset(), dict(proof, model='incomplete_evidence')
    if sum(used for _, _, used in records) != world.spent:
        raise ValueError('terminal-state discovery must charge the whole source cohort')
    commands = tuple(sorted(set(cap.allowed_commands) - {world.interface.fallback}))
    model, checks = method.fit([history for history, _, _ in records], commands, cap.substitute)
    shared_goal = None
    if model:
        width, _, _, size, _ = model
        shared_goal = next((history[-1][3]//width for history, raw, _ in records
                            if raw > world.baseline and history[-1][3]//width < size), None)
    table = tables[base.LONG]
    prior = (((base.TAG, base.LONG, table), ()),) if table else ()
    support = {(reading, command) for history, _, _ in records for _, reading, command, _ in history}
    proof = dict(proof, **checks, source_hash=sha256(repr(tuple(records)).encode()).hexdigest())
    return model, shared_goal, prior, support, proof


def screen(world, cap, seed, model, arm):
    width, _, _, size, _ = model
    budget = min(size, method.SEARCH_LIMIT)
    schedule = Random(f'terminal-targets:{seed}')
    if arm == DISTINCT:
        targets = schedule.sample(range(size), budget)
    elif arm == REPLACEMENT:
        targets = [schedule.randrange(size) for _ in range(budget)]
    else:
        targets = [None]*budget
    commands = tuple(sorted(set(cap.allowed_commands) - {world.interface.fallback}))
    random_policy = base.DeadlineController(base.exploration.Nonrepeating(commands, world.interface.fallback, seed))
    baseline = reference(world)
    checked = base.CheckedTrials(base.EvidenceEpisodes(world, world.read_before_action))
    ledger, goal = [], None
    with patch.object(world, 'discovery_scope', True):
        for target in targets:
            actor = random_policy if target is None else base.DeadlineController(method.Policy(baseline, (model, target), True))
            trial, value, charge, valid = base.authenticated_reset(world, checked, actor, cap.catalogue.ordinary,
                                                                 world.baseline, lambda _: world.raw)
            final_observation = trial.trace[-1][2].observation if trial.trace else trial.observation
            word = final_observation[0]
            reached = word//width if type(word) is int and 0 <= word < size*width else None
            ledger.append((target, reached, value, charge, valid))
            if not valid or value < world.baseline:
                break
            if value > world.baseline and reached is not None:
                goal = reached
                break
    if (world.discovery_scope or any(world.discovery_strata)
            or world.spent != sum(charge for _, _, _, charge, _ in ledger)):
        raise ValueError('terminal payoff screens require metered and authenticated resets')
    valid = all(verified and raw >= world.baseline for _, _, raw, _, verified in ledger)
    return goal, tuple(ledger), valid


def case(identity):
    family, law, draw = identity
    seed = f'disclosed-terminal-steering:{family}:{draw}'
    header = dict(task=family, family=family, law=law, draw=draw)
    world = episodes(family, law, 0, f'{seed}:fit')
    try:
        cap = world.pressure_capability()
        if cap is None or not world.interface.can_preserve_retreat or not base.scope.available_scope(cap.catalogue):
            return dict(header, arms={arm: dict(refused=True, charged=world.spent) for arm in ARMS})
        model, shared_goal, prior, support, proof = scout(world, cap, seed)
        source_charge = world.spent
    finally:
        world.close()
    results = {}
    for arm in ARMS:
        goal, ledger, valid = shared_goal, (), proof['valid']
        charge = source_charge
        if model and goal is None:
            world = episodes(family, law, 0, f'{seed}:screen')
            try:
                goal, ledger, valid = screen(world, world.pressure_capability(), seed, model, arm)
                charge += world.spent
            finally:
                world.close()
        rules = (((TAG, arm, (model, goal)), ()),) if goal is not None else prior
        if not valid:
            rules = ()
        with (patch.object(entry, 'restore', restore),
              patch.object(geometry.pressure, 'RESET_REPEATS', geometry.STRESS_REPEATS),
              patch.multiple(displacement, SERVICE=SERVICE, FAMILIES=FAMILIES, episodes=episodes)):
            result = displacement.assessed_support(family, law, seed, rules, charge, support)
        audit = result.pop('audit')
        outcome = audit['status'] if valid else 'mode_mismatch'
        results[arm] = dict(result, **dict(proof, valid=valid), status=outcome, routes=int(bool(rules)),
                            goal_found=goal is not None, goal=goal, screens=ledger)
    return dict(header, source_charge=source_charge, arms=results)


def signature():
    external.lock()
    previous.lock()
    return {name: harness.file_hash(ROOT/name) for name in SOURCES}


def seal():
    if harness.read_json(LOCK) != signature():
        raise ValueError('the registered terminal discovery comparison changed')
    return harness.file_hash(LOCK)


def matrix(shards=SHARDS):
    seal()
    return [dict(task=family, law=law, shard=shard) for family in sorted(FAMILIES)
            for law, shard in product(laws(family), range(shards))]


def roster(family, law, shard, engineering=False):
    if family not in FAMILIES or law not in laws(family) or not 0 <= shard < SHARDS:
        raise ValueError('the record requires the registered family, law and shard')
    draws = (ENGINEERING,) if engineering else DRAWS[shard::SHARDS]
    return [(family, law, draw) for draw in draws]


def cell(rows, arm):
    with patch.multiple(scorer, FULL=RANDOM, PARITY=REPLACEMENT, REFUSAL=REFUSAL):
        result = scorer.cell(rows, arm)
    if result['family'] == REFUSAL:
        return dict(result, refusal_upper=upper_binomial(result['draws'] - result['refused'], result['draws'], .00005))
    records = [row['arms'][arm] for row in rows]
    actions = sum(record['assessed_actions'] for record in records)
    deviations = sum(record['deviations'] for record in records)
    absent = sum(record['unsupported_deviations'] for record in records)
    result.update(model_draws=sum(record['model'] == 'validated' for record in records),
                  goal_draws=sum(record['goal_found'] for record in records),
                  mean_screen_count=mean(len(record['screens']) for record in records),
                  mean_observed_endpoints=mean(len({reached for _, reached, _, _, _ in record['screens']
                                                   if reached is not None}) for record in records),
                  assessed_actions=actions, deviations=deviations, unsupported_deviations=absent,
                  unsupported_action_mass=absent/actions if actions else 0.)
    for baseline in (RANDOM, REPLACEMENT):
        successes = [int(record['goal_found']) - int(row['arms'][baseline]['goal_found'])
                     for record, row in zip(records, rows, strict=True)]
        result[f'goal_lift_over_{baseline}'] = bounded_lower(successes)
    return result


def verdict(cells):
    primary = [row for row in cells if row['arm'] == DISTINCT and row['family'] != REFUSAL]
    targets = [row for row in primary if row['family'] == RESERVE and row['law'] in PRIMARY_LAWS]
    controls = [row for row in cells if row['family'] == REFUSAL]
    comparators = RANDOM, REPLACEMENT
    gates = dict(joint_80=len(targets) == len(PRIMARY_LAWS) and all(row['joint_80'] for row in targets),
                 goal_lift=all(row[f'goal_lift_over_{arm}'] >= .20 for row in targets for arm in comparators),
                 gain_lift=all(row[f'lift_over_{arm}'] >= .15 for row in targets for arm in comparators),
                 preservation=all(row[f'lift_over_{arm}'] >= -.05 for row in primary if row not in targets
                                  for arm in comparators),
                 scope=all(row['scope_failures'] == 0 for row in primary),
                 harm=all(row['unconditional_upper'] <= .05 and
                          (row['conditional_upper'] is None or row['conditional_upper'] <= .05) for row in primary),
                 refusal=all(row['refused'] == row['draws'] and row['refusal_upper'] <= .05 for row in controls))
    return dict(gates=gates, passed=all(gates.values()))


TRIAL = SimpleNamespace(FAMILIES={family: SimpleNamespace(MEMORY_FAMILY=family) for family in FAMILIES},
                        ARMS=ARMS, matrix=matrix, case=case)


def registration():
    return patch.multiple(harness, SHARDS=SHARDS, trial=TRIAL, seal=seal, roster=roster, cell=cell, verdict=verdict)


if __name__ == '__main__':
    with patch.object(cli, 'registration', registration):
        cli.main()
