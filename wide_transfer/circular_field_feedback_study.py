"""Compare linear and wrapped displacement on the same authenticated trajectories."""

from itertools import product
from statistics import mean
from types import SimpleNamespace
from unittest.mock import patch

from wide_transfer import circular_field_feedback as feedback
from wide_transfer import exclusive_preview_external_panel as tracking_panel
from wide_transfer import pending_event_study as summary
from wide_transfer import persistent_report_external_panel as phase_panel
from wide_transfer import ranking_feature_selection_study as harness
from wide_transfer import readout_decision_selection as entry
from wide_transfer import readout_decision_selection_study as cli
from wide_transfer import recurrent_pressure_admission_development as pressure
from wide_transfer import terminal_evidence_study as base
from wide_transfer import validated_structure_external_panel as elastic_panel
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.recurrent_interface_invariance import Reference
from wide_transfer.study import upper_binomial
from wide_transfer.verify import ROOT


LINEAR, CIRCULAR = 'unwrapped_field_feedback', 'wrapped_field_feedback'
ARMS = LINEAR, CIRCULAR
PHASE, TRACK, ELASTIC, REFUSAL = phase_panel.tasks.PHASE, tracking_panel.tasks.TRACK, elastic_panel.tasks.FLEXURE, phase_panel.REFUSAL
FAMILIES = {PHASE: phase_panel, TRACK: tracking_panel, ELASTIC: elastic_panel, REFUSAL: phase_panel}
TARGETS = 'stationary', 'dynamics', 'objective', 'actions'
SHARDS, STRESS_REPEATS = base.SHARDS, 16
DRAWS, ENGINEERING = tuple(range(2028400, 2028912)), 2028999
LOCK = ROOT / 'wide_transfer/circular-field-feedback-lock.json'
SOURCES = (
    'WIDE_TRANSFER_CIRCULAR_FIELD_FEEDBACK.md', '.github/workflows/wide-transfer-circular-field-feedback.yml',
    'wide_transfer/circular_field_feedback.py', 'wide_transfer/circular_field_feedback_study.py',
    'wide_transfer/persistent-report-external-lock.json', 'wide_transfer/persistent-report-external-panel-verdict.json',
    'wide_transfer/exclusive-preview-external-lock.json', 'wide_transfer/validated-structure-external-lock.json',
    'wide_transfer/terminal-evidence-planning-lock.json', 'wide_transfer/projected_delayed_control.py',
)


def laws(family):
    if family == ELASTIC:
        return 'stationary', 'objective', *base.scope.ADVERSE
    return FAMILIES[family].regimes(family)


def episodes(family, law, switch, seed):
    return FAMILIES[family].Episodes(family, law, switch, seed)


def reference(world):
    original = FAMILIES[world.family].reference(world)
    return Reference(original, lambda observation: observation[0] if isinstance(observation, tuple) else observation)


def ceiling(family, law):
    return FAMILIES[family].ceiling(family, law)


SERVICE = SimpleNamespace(Episodes=episodes, reference=reference, ceiling=ceiling)


def restore(reference, horizon, rules, *, evidence=False):
    tag, _, program = rules[0][0]
    if tag == base.TAG:
        return base.restore(reference, horizon, rules, evidence=evidence)
    if tag != 'checked_circular_coordinates':
        raise ValueError('the entry check requires a registered coordinate controller')
    return DeadlineController(feedback.Policy(reference, program, evidence))


def case(identity):
    family, law, draw = identity
    seed = f'disclosed-circular-field:{family}:{draw}'
    world = episodes(family, law, 0, f'{seed}:fit')
    header = dict(task=family, family=family, law=law, draw=draw)
    records = []
    old_fit = base.planning.fit

    def capture(evidence, fallback):
        records.extend(evidence)
        return old_fit(evidence, fallback)

    try:
        cap = world.pressure_capability()
        if cap is None or not world.interface.can_preserve_retreat or not base.scope.available_scope(cap.catalogue):
            return dict(header, arms={arm: dict(refused=True, charged=world.spent) for arm in ARMS})
        with patch.object(base.planning, 'fit', capture):
            categorical, evidence = base.candidates(world, cap, seed)
        charge = world.spent
        commands = tuple(sorted(set(cap.allowed_commands) - {world.interface.fallback}))
    finally:
        world.close()
    table = categorical[base.LONG]
    prior = (((base.TAG, base.LONG, table), ()),) if table else ()
    results = {}
    with patch.object(entry, 'restore', restore), patch.object(pressure, 'RESET_REPEATS', STRESS_REPEATS):
        for arm in ARMS:
            program, check = feedback.fit(records, commands, periodic=arm == CIRCULAR)
            rules = ((('checked_circular_coordinates', arm, program), ()),) if program else prior
            result = entry.admit_and_assess(SERVICE, family, law, seed, rules, charge)
            audit = result.pop('audit')
            results[arm] = dict(result, **evidence, **check, status=audit['status'], routes=int(bool(rules)),
                                bank=int(bool(program)))
    return dict(header, arms=results)


def signature():
    phase_panel.lock()
    tracking_panel.lock()
    elastic_panel.lock()
    base.seal()
    return {name: harness.file_hash(ROOT / name) for name in SOURCES}


def seal():
    if harness.read_json(LOCK) != signature():
        raise ValueError('the registered circular readout comparison changed')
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
    with patch.multiple(summary, UNORDERED=LINEAR, REFUSAL=REFUSAL):
        report = summary.cell(rows, arm)
    if report['family'] == REFUSAL:
        report['refusal_upper'] = upper_binomial(report['draws'] - report['refused'], report['draws'], .00005)
    else:
        records = [row['arms'][arm] for row in rows]
        fitted = [row for row in records if row['circular'] == 'validated']
        report['model_releases'] = sum(row['approved'] for row in fitted)
        report['mean_angular_return_ratio'] = mean(row['angular_return_ratio'] for row in fitted) if fitted else None
    return report


def verdict(cells):
    evaluated = [row for row in cells if row['arm'] == CIRCULAR and row['family'] != REFUSAL]
    target = [row for row in evaluated if row['family'] == PHASE and row['law'] in TARGETS]
    refusal = [row for row in cells if row['family'] == REFUSAL]
    lift = f'lift_over_{LINEAR}'
    gates = dict(
        joint_80=len(target) == len(TARGETS) and all(row['joint_80'] for row in target),
        geometry_lift=all(row[lift] >= .10 for row in target),
        preservation=all(row[lift] >= -.05 for row in evaluated if row['family'] != PHASE),
        scope=all(row['scope_failures'] == 0 for row in evaluated),
        harm=all(row['unconditional_upper'] <= .05 and
                 (row['conditional_upper'] is None or row['conditional_upper'] <= .05) for row in evaluated),
        refusal=all(row['refused'] == row['draws'] and row['refusal_upper'] <= .05 for row in refusal),
    )
    return dict(gates=gates, passed=all(gates.values()))


TRIAL = SimpleNamespace(FAMILIES={family: SimpleNamespace(MEMORY_FAMILY=family) for family in FAMILIES},
                        ARMS=ARMS, matrix=matrix, case=case)


def registration():
    return patch.multiple(harness, SHARDS=SHARDS, trial=TRIAL, seal=seal, roster=roster, cell=cell, verdict=verdict)


if __name__ == '__main__':
    with patch.object(cli, 'registration', registration):
        cli.main()
