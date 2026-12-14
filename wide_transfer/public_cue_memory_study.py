"""Compare retaining a cue with equally charged sustained and current-reading policies."""

from hashlib import sha256
from itertools import product
from random import Random
from statistics import mean
from types import SimpleNamespace
from unittest.mock import patch

from wide_transfer import evidence_selected_control as discovery
from wide_transfer import evidence_selected_external_panel as design
from wide_transfer import public_cue_memory as method
from wide_transfer import terminal_outcome_steering_study as common
from wide_transfer.local_effect_composition_study import bounded_lower
from wide_transfer.panel import REGIMES
from wide_transfer.study import upper_binomial
from wide_transfer.verify import ROOT


GRAPH, PULSE, CONSTANT, RETAINED = 'categorical_graph', 'current_cue', 'constant_after_cue', 'retained_cue'
ARMS = GRAPH, PULSE, CONSTANT, RETAINED
TEACHING, RACES, REFUSAL = design.tasks.TEACHING, design.tasks.RACES, design.REFUSAL
FAMILIES = TEACHING, RACES, REFUSAL
SOURCE, SEARCH, REFINE, FINALISTS = 24, 72, 12, 3
FIT_CHARGE, STRESS, SHARDS, TAIL = 22528, 16, 4, .00005
DRAWS, ENGINEERING = tuple(range(2053000, 2053512)), 2052999
LOCK = ROOT / 'wide_transfer/public-cue-memory-lock.json'
SOURCES = (
    'WIDE_TRANSFER_PUBLIC_CUE_MEMORY.md', '.github/workflows/wide-transfer-public-cue-memory.yml',
    'wide_transfer/public_cue_memory.py', 'wide_transfer/public_cue_memory_study.py',
    'wide_transfer/evidence_selected_external_tasks.py', 'wide_transfer/evidence_selected_external_panel.py',
    'wide_transfer/evidence-selected-qualification-lock.json', 'wide_transfer/evidence-selected-external-panel-verdict.json',
    'wide_transfer/evidence_selected_control.py', 'wide_transfer/terminal_evidence_planning.py',
    'wide_transfer/nonrepeating_transition_credit.py', 'wide_transfer/readout_decision_selection.py',
    'wide_transfer/sequential_readout_entry.py', 'wide_transfer/reset_receipt_development.py',
    'wide_transfer/terminal_outcome_steering_study.py', 'wide_transfer/terminal_evidence_study.py',
    'wide_transfer/ranking_feature_selection_study.py', 'wide_transfer/local_effect_composition_study.py',
    'wide_transfer/recurrent_pressure_admission_development.py', 'wide_transfer/reset_role_evaluation.py',
    'wide_transfer/compact_readout_development.py', 'wide_transfer/study.py',
    'wide_transfer/recurrent-replication-native-requirements.txt', 'wide_transfer/readout-boundary-native-requirements.txt',
    'wide_transfer/renewal-readout-native-requirements.txt',
)
base, entry, harness, cli = common.base, common.entry, common.harness, common.cli


def restore(reference, horizon, rules, *, evidence=False):
    tag, _, specification = rules[0][0]
    if tag == method.TAG:
        return base.DeadlineController(method.Policy(reference, specification, evidence))
    return base.restore(reference, horizon, rules, evidence=evidence)


def neutral_source(world, capability, seed):
    commands = tuple(sorted(set(capability.allowed_commands) - {world.interface.fallback}))
    reference, score = design.reference(world), lambda _: world.raw
    logger = base.DeadlineController(base.exploration.Nonrepeating(commands, reference.fallback, f'{seed}:source'))
    source = discovery.Trials(world, capability, FIT_CHARGE, world.baseline, score)
    with patch.object(world, 'discovery_scope', True):
        episodes = source.gather(logger, SOURCE, 'cue_roles')
    if sum(row[2] for row in source.receipts) != world.spent or world.discovery_scope or any(world.discovery_strata):
        raise ValueError('every public-history observation needs a charged neutral receipt')
    fingerprint = sha256(repr(tuple((discovery.words_and_commands(trial), raw) for trial, raw in episodes)).encode()).hexdigest()
    return episodes, commands, tuple(source.receipts), fingerprint


def proposals(arm, pairs, commands, source, reference, floor):
    if arm == GRAPH:
        history = [(*discovery.words_and_commands(episode, include_terminal=True), value - floor)
                   for episode, value in source]
        if not any(value > 0. for _, _, value in history):
            return ()
        edges, credit = base.planning.fit(history, reference.fallback)
        tables = dict.fromkeys(base.planning.plan(edges, credit, depth) for depth in (1, 4, 12))
        return tuple((((base.TAG, GRAPH, table), ()),) for table in tables if table)
    specifications = method.proposals(pairs, commands, arm != PULSE, shared_binding=arm == CONSTANT)
    return tuple((((method.TAG, arm, specification), ()),) for specification in specifications)


def order_trials(indices, quota, rng):
    copies, remainder = divmod(quota, len(indices))
    schedule = list(indices) * copies + rng.sample(indices, remainder)
    rng.shuffle(schedule)
    return schedule


def compare_candidates(world, capability, seed, bank, upstream):
    if not bank:
        return (), (), True
    reference = design.reference(world)
    actors = [restore(reference, world.interface.horizon, rules, evidence=True) for rules in bank]
    meter = discovery.Trials(world, capability, FIT_CHARGE - upstream, world.baseline, lambda _: world.raw)
    if meter.available() < SEARCH + REFINE or len(bank) > SEARCH:
        return (), (), True
    rng = Random(f'{seed}:equal-budget-probes')

    def rank(indices, quota):
        outcomes = {index: [] for index in indices}
        for index in order_trials(indices, quota, rng):
            trial = meter.sample(actors[index], 'candidate_probe')
            if trial is None:
                return []
            _, payout = trial
            outcomes[index].append(payout)
        return sorted(indices, key=lambda index: (-mean(outcomes[index]), index))

    with patch.object(world, 'discovery_scope', True):
        finalists = rank(list(range(len(bank))), SEARCH)[:FINALISTS]
        selected = rank(finalists, REFINE) if finalists else []
    if sum(row[2] for row in meter.receipts) != world.spent or world.discovery_scope or any(world.discovery_strata):
        raise ValueError('the selected policy must come from fully charged, scoped queries')
    return bank[selected[0]] if selected else (), tuple(meter.receipts), meter.clean


SERVICE = SimpleNamespace(Episodes=design.Episodes, reference=design.reference, ceiling=design.ceiling)


def case(identity):
    family, law, draw = identity
    seed = f'disclosed-retained-cue:{family}:{draw}'
    header = dict(family=family, task=family, law=law, draw=draw)
    world = design.Episodes(family, law, 0, f'{seed}:source')
    try:
        capability = world.pressure_capability()
        if capability is None or not world.interface.can_preserve_retreat or not base.scope.available_scope(capability.catalogue):
            return dict(header, arms=dict.fromkeys(ARMS, dict(refused=True, charged=world.spent)))
        records, commands, receipts, fingerprint = neutral_source(world, capability, seed)
        charge, reference, floor = world.spent, design.reference(world), world.baseline
        controlled = tuple(command for command in commands if command != capability.substitute)
    finally:
        world.close()

    valid_source = len(records) == SOURCE
    pairs = method.cue_pairs([discovery.words_and_commands(trial)[0] for trial, _ in records]) if valid_source else ()
    outcomes = {}
    with patch.object(entry, 'restore', restore), patch.object(entry.pressure, 'RESET_REPEATS', STRESS):
        for arm in ARMS:
            bank = proposals(arm, pairs, controlled, records, reference, floor) if valid_source else ()
            world = design.Episodes(family, law, 0, f'{seed}:query')
            try:
                selected, screened, valid = compare_candidates(world, world.pressure_capability(), seed, bank, charge)
                used = world.spent
            finally:
                world.close()
            result = entry.admit_and_assess(SERVICE, family, law, seed, selected, charge + used)
            audit = result.pop('audit')
            outcome = audit['status'] if valid_source and valid else 'mode_mismatch'
            outcomes[arm] = dict(result, status=outcome, fitted=len(bank), selection_charge=used,
                                 selection_resets=len(screened), cue=selected[0][0][2][:2] if selected and arm != GRAPH else (),
                                 source_charge=charge, audit_charge=result['charged']-charge-used,
                                 query_gain=max((payoff-floor for _, payoff, _, _ in screened), default=0.))
    return dict(header, arms=outcomes, source_digest=fingerprint, cue_pairs=pairs, source_resets=len(receipts))


def cell(rows, arm):
    values = [row['arms'][arm] for row in rows]
    family, law, draws = rows[0]['family'], rows[0]['law'], len(rows)
    result = dict(family=family, law=law, arm=arm, draws=draws)
    if family == REFUSAL:
        refused = sum(row == dict(refused=True, charged=0) for row in values)
        return dict(result, refused=refused, refusal_upper=upper_binomial(draws-refused, draws, TAIL))
    gains = [row['offered'] for row in values]
    admitted = [row for row in values if row['approved']]
    faults = sum(row['losses'] > 0 for row in admitted)
    scope_failures = sum(row['status'] == 'mode_mismatch' for row in values)
    conditional = upper_binomial(faults, len(admitted), TAIL) if admitted else None
    unconditional = upper_binomial(faults + scope_failures, draws, TAIL)
    lower = bounded_lower(gains)
    result.update(gain=mean(gains), gain_lower=lower, active=len(admitted), scope_failures=scope_failures,
                  raw_loss_draws=faults, conditional_upper=conditional, unconditional_upper=unconditional,
                  release_upper=upper_binomial(len(admitted), draws, TAIL),
                  pressure_rejections=sum(row['status'] == 'probe_loss' for row in values),
                  candidate_draws=sum(row['fitted'] > 0 for row in values),
                  cue_draws=sum(bool(row['cue_pairs']) for row in rows),
                  query_positive=sum(row['query_gain'] > 0. for row in values),
                  mean_source_charge=mean(row['source_charge'] for row in values),
                  mean_selection_charge=mean(row['selection_charge'] for row in values),
                  mean_audit_charge=mean(row['audit_charge'] for row in values))
    safe = conditional is not None and max(conditional, unconditional) <= .05
    for target in (80, 90):
        result[f'joint_{target}'] = safe and lower >= target / 100
    for control in (GRAPH, PULSE, CONSTANT):
        result[f'lift_over_{control}'] = bounded_lower([
            gain-row['arms'][control]['offered'] for gain,row in zip(gains,rows,strict=True)])
    return result


def verdict(cells):
    primary = [row for row in cells if row['arm'] == RETAINED and row['family'] != REFUSAL]
    ordinary = [row for row in primary if row['law'] in REGIMES]
    adverse = [row for row in primary if row['law'] not in REGIMES]
    controls = [row for row in cells if row['family'] == REFUSAL]
    if len(ordinary) != 10 or len(adverse) != 4 or len(controls) != 8:
        raise ValueError('each registered law and arm must be scored')
    gates = dict(
        ordinary_joint_80=all(row['joint_80'] for row in ordinary),
        cue_conditioning=all(sum(min(row[f'lift_over_{control}'] for control in (GRAPH, PULSE, CONSTANT)) >= .20
                                 for row in ordinary if row['family'] == family) >= 4 for family in (TEACHING, RACES)),
        recoding=all(row['joint_80'] and row[f'lift_over_{CONSTANT}'] >= .20
                     for row in ordinary if row['law'] == 'observation'),
        harm=all(row['unconditional_upper'] <= .05 and
                 (row['conditional_upper'] is None or row['conditional_upper'] <= .05) for row in primary),
        adverse_decline=all(row['release_upper'] <= .05 for row in adverse),
        scope=all(row['scope_failures'] == 0 for row in primary),
        refusal=all(row['refused'] == row['draws'] and row['refusal_upper'] <= .05 for row in controls),
    )
    return dict(gates=gates, passed=all(gates.values()), joint_80=sum(row['joint_80'] for row in ordinary),
                joint_90=sum(row['joint_90'] for row in ordinary))


def signature():
    return {name: harness.file_hash(ROOT / name) for name in SOURCES}


def seal():
    if harness.read_json(LOCK) != signature():
        raise ValueError('the declared cue comparison changed')
    return harness.file_hash(LOCK)


def matrix(shards=SHARDS):
    seal()
    return [dict(task=family, law=law, shard=shard) for family in sorted(FAMILIES)
            for law, shard in product(design.regimes(family), range(shards))]


def roster(family, law, shard, engineering=False):
    if family not in FAMILIES or law not in design.regimes(family) or not 0 <= shard < SHARDS:
        raise ValueError('select a registered family, law and shard')
    draws = (ENGINEERING,) if engineering else DRAWS[shard::SHARDS]
    return [(family, law, draw) for draw in draws]


TRIAL = SimpleNamespace(FAMILIES={family: SimpleNamespace(MEMORY_FAMILY=family) for family in FAMILIES},
                        ARMS=ARMS, matrix=matrix, case=case)


def registration():
    return patch.multiple(harness, SHARDS=SHARDS, trial=TRIAL, seal=seal, roster=roster, cell=cell, verdict=verdict)


if __name__ == '__main__':
    with patch.object(cli, 'registration', registration):
        cli.main()
