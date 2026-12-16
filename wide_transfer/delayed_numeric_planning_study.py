"""Vary lookahead depth on the same authenticated delayed numeric model."""

from itertools import product
from types import SimpleNamespace
from unittest.mock import patch

from wide_transfer import composed_feedback_external_panel as rail
from wide_transfer import delayed_numeric_planning as learner
from wide_transfer import ranking_feature_selection_study as harness
from wide_transfer import readout_decision_selection_study as cli
from wide_transfer import recurrent_pressure_admission_development as pressure
from wide_transfer import revisit_reference_study as scoring
from wide_transfer import structured_history_external_panel as thermal
from wide_transfer import terminal_evidence_study as base
from wide_transfer import validated_structure_external_panel as external
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.verify import ROOT


SHORT, LONG = 'first_effect_numeric', 'six_step_numeric'
ARMS = SHORT, LONG
TARGET, REFUSAL = external.tasks.FLEXURE, external.REFUSAL
FAMILIES = {TARGET: external, external.tasks.INTERVALS: external, REFUSAL: external,
            thermal.tasks.THERMAL: thermal, rail.tasks.RAIL: rail}
SHARDS, RESETS, STRESS_REPEATS = base.SHARDS, 109, 16
DRAWS, ENGINEERING = tuple(range(2020400, 2020912)), 2020999
LOCK = ROOT / 'wide_transfer/delayed-numeric-planning-lock.json'
SOURCES = (
    'WIDE_TRANSFER_DELAYED_NUMERIC_PLANNING.md', '.github/workflows/wide-transfer-delayed-numeric-planning.yml',
    'wide_transfer/delayed_numeric_planning.py', 'wide_transfer/delayed_numeric_planning_study.py',
    'wide_transfer/budgeted-transition-lock.json', 'wide_transfer/budgeted-transition-verdict.json',
    'wide_transfer/validated-structure-external-lock.json', 'wide_transfer/projected-delayed-control-lock.json',
    'wide_transfer/terminal-evidence-planning-lock.json', 'wide_transfer/planned-pressure-lock.json',
)


def laws(family):
    panel = FAMILIES[family]
    return panel.regimes(family) if family == REFUSAL else ('stationary', panel.NOMINATIONS[family], *base.scope.ADVERSE)


def restore(reference, horizon, rules, *, evidence=False):
    tag, _, table = rules[0][0]
    if tag == base.TAG:
        return base.restore(reference, horizon, rules, evidence=evidence)
    if tag != 'checked_two_tick_numeric':
        raise ValueError('the audit needs the registered delayed controller')
    return DeadlineController(learner.Feedback(reference, table, evidence, previous=True))


def proposals(world, capability, seed):
    evidence = []
    fit_graph = base.planning.fit

    def capture(records, fallback):
        evidence.extend(records)
        return fit_graph(records, fallback)

    with patch.object(base.planning, 'fit', capture):
        categorical, stats = base.candidates(world, capability, seed)
    table = categorical[base.LONG]
    fallback = (((base.TAG, base.LONG, table), ()),) if table else ()
    lengths = {len(actions) for _, actions, _ in evidence}
    if not evidence or len(lengths) != 1 or min(lengths) < 4:
        return dict.fromkeys(ARMS, fallback), dict(stats, projection='missing_transition_evidence')
    commands = tuple(sorted(set(capability.allowed_commands) - {world.interface.fallback}))
    tables, checks = learner.fit(evidence, commands)
    if not tables:
        return dict.fromkeys(ARMS, fallback), dict(stats, **checks)
    rules = {arm: ((('checked_two_tick_numeric', arm, tables[depth]), ()),)
             for arm, depth in zip(ARMS, learner.BACKUPS, strict=True)}
    return rules, dict(stats, **checks)


def case(identity):
    family, law, draw = identity
    seed = f'disclosed-delayed-numeric-planning:{family}:{draw}'
    header = dict(task=family, family=family, law=law, draw=draw)
    with patch.multiple(base, FAMILIES=FAMILIES, RESETS=RESETS):
        world = base.episodes(family, law, 0, f'{seed}:fit')
        try:
            capability = world.pressure_capability()
            if (capability is None or not world.interface.can_preserve_retreat
                    or not base.scope.available_scope(capability.catalogue)):
                return dict(header, arms={arm: dict(refused=True, charged=world.spent) for arm in ARMS})
            rules, metadata = proposals(world, capability, seed)
            spent = world.spent
        finally:
            world.close()

        results = {}
        with (patch.object(base.entry, 'restore', restore),
              patch.object(pressure, 'RESET_REPEATS', STRESS_REPEATS)):
            for arm in ARMS:
                selected = rules[arm]
                outcome = base.entry.admit_and_assess(base.SERVICE, family, law, seed, selected, spent)
                audit = outcome.pop('audit')
                results[arm] = dict(outcome, **metadata, status=audit['status'], routes=int(bool(selected)))
    return dict(header, arms=results)


def signature():
    external.lock()
    base.seal()
    return {name: harness.file_hash(ROOT / name) for name in SOURCES}


def seal():
    if harness.read_json(LOCK) != signature():
        raise ValueError('the prospective delayed lookahead comparison changed')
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
    with patch.multiple(scoring, FULL=SHORT, PARITY=SHORT, REFUSAL=REFUSAL):
        summary = scoring.cell(rows, arm)
    if summary['family'] != REFUSAL:
        values = [row['arms'][arm] for row in rows]
        summary['delay_validated'] = sum(value.get('two_tick', False) for value in values)
        summary['projection_validated'] = sum(value['projection'] == 'validated' for value in values)
        summary['projection_admitted'] = sum(value['mode'] == arm and value['approved'] for value in values)
    return summary


def verdict(cells):
    with patch.multiple(base, SHORT=SHORT, LONG=LONG, REFUSAL=REFUSAL, TARGET=TARGET):
        result = base.verdict(cells)
    gates = result['gates']
    gates['elastic_joint_80'] = gates.pop('rail_joint_80')
    gates['elastic_lift'] = gates.pop('rail_lift')
    return result


TRIAL = SimpleNamespace(FAMILIES={family: SimpleNamespace(MEMORY_FAMILY=family) for family in FAMILIES},
                        ARMS=ARMS, matrix=matrix, case=case)


def registration():
    return patch.multiple(harness, SHARDS=SHARDS, trial=TRIAL, seal=seal, roster=roster, cell=cell, verdict=verdict)


if __name__ == '__main__':
    with patch.object(cli, 'registration', registration):
        cli.main()
