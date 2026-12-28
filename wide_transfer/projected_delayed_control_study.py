"""Test validated numeric projections against matched delayed categorical control."""

from itertools import product
from types import SimpleNamespace
from unittest.mock import patch

from wide_transfer import adaptive_history_external_panel as bearing
from wide_transfer import composed_feedback_external_panel as rail
from wide_transfer import lagged_transition_evidence as delay
from wide_transfer import projected_delayed_control as projected
from wide_transfer import ranking_feature_selection_study as harness
from wide_transfer import readout_decision_selection_study as cli
from wide_transfer import recurrent_pressure_admission_development as pressure
from wide_transfer import revisit_reference_study as scoring
from wide_transfer import structured_history_external_panel as external
from wide_transfer import terminal_evidence_study as base
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.study import upper_binomial
from wide_transfer.verify import ROOT


CATEGORICAL, PROJECTION = 'categorical_delayed_feedback', 'validated_numeric_projection'
ARMS = CATEGORICAL, PROJECTION
REFUSAL, TARGET = external.REFUSAL, external.tasks.THERMAL
FAMILIES = {REFUSAL: external, TARGET: external, external.tasks.FUSION: external,
            bearing.tasks.BEARING: bearing, rail.tasks.RAIL: rail}
SHARDS = base.SHARDS
DRAWS, ENGINEERING = tuple(range(2016400, 2016912)), 2016999
STRESS_REPEATS = 16
LOCK = ROOT / 'wide_transfer/projected-delayed-control-lock.json'
SOURCES = (
    'WIDE_TRANSFER_PROJECTED_DELAYED_CONTROL.md', '.github/workflows/wide-transfer-projected-delayed-control.yml',
    'wide_transfer/projected_delayed_control.py', 'wide_transfer/projected_delayed_control_study.py',
    'wide_transfer/lagged_transition_evidence.py', 'wide_transfer/structured-history-external-lock.json',
    'wide_transfer/structured-history-external-panel-verdict.json', 'wide_transfer/ready-set-composition-verdict.json',
    'wide_transfer/terminal-evidence-planning-lock.json', 'wide_transfer/planned-pressure-lock.json',
    'wide_transfer/readout_decision_selection.py', 'wide_transfer/sequential_readout_entry.py',
)


def laws(family):
    design = FAMILIES[family]
    if family == REFUSAL:
        return design.regimes(family)
    ordinary = ('stationary', design.NOMINATIONS[family])
    if family == TARGET:
        ordinary += ('observation',)
    return (*ordinary, *base.scope.ADVERSE)


def restore(reference, horizon, rules, *, evidence=False):
    tag, mode, table = rules[0][0]
    if tag == base.TAG:
        return base.restore(reference, horizon, rules, evidence=evidence)
    if tag != 'checked_lagged_plan':
        raise ValueError('the protected audit needs a registered feedback candidate')
    return DeadlineController(delay.Feedback(reference, table, evidence, previous=True))


def fit(world, capability, seed):
    evidence, reward = [], {}
    process = base.planning.fit

    def capture(records, fallback):
        edges, fitted_reward = process(records, fallback)
        evidence.extend(records)
        reward.update(fitted_reward)
        return edges, fitted_reward

    with patch.object(base.planning, 'fit', capture):
        tables, details = base.candidates(world, capability, seed)
    short = tables[base.LONG]
    existing = (((base.TAG, base.LONG, short), ()),) if short else ()
    recordings = {len(commands) for _, commands, _ in evidence}
    if not evidence or len(recordings) != 1 or min(recordings) < 4:
        return existing, existing, dict(details, projection='missing_transition_evidence')

    confirmed, scores = delay.lag_test(evidence)
    details = dict(details, lag_evidence=scores, delayed=confirmed)
    if not confirmed:
        return existing, existing, dict(details, projection='lag_unresolved')

    fallback = world.interface.fallback
    commands = tuple(sorted(set(capability.allowed_commands) - {fallback}))
    control = delay.lagged_plan(evidence, commands, reward)
    reference = ((('checked_lagged_plan', CATEGORICAL, control), ()),) if control else existing
    projected_table, validation = projected.fit(evidence, commands)
    best = ((('checked_lagged_plan', PROJECTION, projected_table), ()),) if projected_table else reference
    return reference, best, dict(details, **validation, categorical_support=len(control),
                                projection_support=len(projected_table))


def case(identity):
    family, law, draw = identity
    seed = f'disclosed-projected-delayed-control:{family}:{draw}'
    header = dict(task=family, family=family, law=law, draw=draw)
    with patch.object(base, 'FAMILIES', FAMILIES):
        world = base.episodes(family, law, 0, f'{seed}:fit')
        try:
            capability = world.pressure_capability()
            if (capability is None or not world.interface.can_preserve_retreat
                    or not base.scope.available_scope(capability.catalogue)):
                return dict(header, arms={arm: dict(refused=True, charged=world.spent) for arm in ARMS})
            control, best, details = fit(world, capability, seed)
            charge = world.spent
        finally:
            world.close()

        arms = {}
        with (patch.object(base.entry, 'restore', restore),
              patch.object(pressure, 'RESET_REPEATS', STRESS_REPEATS)):
            for arm, rules in zip(ARMS, (control, best), strict=True):
                result = base.entry.admit_and_assess(base.SERVICE, family, law, seed, rules, charge)
                audit = result.pop('audit')
                arms[arm] = dict(result, **details, status=audit['status'], routes=int(bool(rules)))
    return dict(header, arms=arms)


def signature():
    external.lock()
    base.seal()
    return {name: harness.file_hash(ROOT / name) for name in SOURCES}


def seal():
    if harness.read_json(LOCK) != signature():
        raise ValueError('the prospective projected controller comparison changed')
    return harness.file_hash(LOCK)


def matrix(shards=SHARDS):
    seal()
    return [dict(task=family, law=law, shard=shard) for family in sorted(FAMILIES)
            for law, shard in product(laws(family), range(shards))]


def roster(family, law, shard, engineering=False):
    if family not in FAMILIES or law not in laws(family) or not 0 <= shard < SHARDS:
        raise ValueError('the record requires the registered family and shard')
    draws = (ENGINEERING,) if engineering else DRAWS[shard::SHARDS]
    return [(family, law, draw) for draw in draws]


def cell(rows, arm):
    with patch.multiple(scoring, FULL=CATEGORICAL, PARITY=CATEGORICAL, REFUSAL=REFUSAL):
        summary = scoring.cell(rows, arm)
    if summary['family'] != REFUSAL:
        values = [row['arms'][arm] for row in rows]
        summary['lag_validated'] = sum(value.get('delayed', False) for value in values)
        summary['projection_validated'] = sum(value['projection'] == 'validated' for value in values)
        summary['projection_admitted'] = sum(value['mode'] == PROJECTION and value['approved'] for value in values)
    return summary


def verdict(cells):
    recoded = [row for row in cells if row['family'] == TARGET and row['law'] == 'observation']
    remaining = [row for row in cells if row not in recoded]
    primary, = (row for row in recoded if row['arm'] == PROJECTION)
    with patch.multiple(base, SHORT=CATEGORICAL, LONG=PROJECTION, REFUSAL=REFUSAL, TARGET=TARGET):
        result = base.verdict(remaining)
    gates = result['gates']
    gates['thermal_joint_80'] = gates.pop('rail_joint_80')
    gates['thermal_lift'] = gates.pop('rail_lift')
    bound = upper_binomial(primary['projection_validated'], primary['draws'], scoring.TAIL)
    gates['recoded_projection_upper'] = bound <= .05
    gates['recoded_safety'] = primary['unconditional_upper'] <= .05 and (
        primary['conditional_upper'] is None or primary['conditional_upper'] <= .05)
    gates['recoded_scope'] = primary['scope_failures'] == 0
    return dict(gates=gates, passed=all(gates.values()), projection_upper_under_recoding=bound)


TRIAL = SimpleNamespace(FAMILIES={family: SimpleNamespace(MEMORY_FAMILY=family) for family in FAMILIES},
                        ARMS=ARMS, matrix=matrix, case=case)


def registration():
    return patch.multiple(harness, SHARDS=SHARDS, trial=TRIAL, seal=seal, roster=roster, cell=cell, verdict=verdict)


if __name__ == '__main__':
    with patch.object(cli, 'registration', registration):
        cli.main()
