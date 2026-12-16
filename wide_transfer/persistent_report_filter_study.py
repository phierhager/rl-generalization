"""Compare filtering and using the last report after the same protected acquisition."""

from hashlib import sha256
from itertools import product
from statistics import mean
from types import SimpleNamespace
from unittest.mock import patch

from wide_transfer import exclusive_preview_external_panel as current
from wide_transfer import pending_event_study as base
from wide_transfer import persistent_report_filter as learner
from wide_transfer import ranking_feature_selection_study as harness
from wide_transfer import readout_decision_selection as entry
from wide_transfer import readout_decision_selection_study as cli
from wide_transfer import readout_recovery_external_panel as earlier
from wide_transfer import recurrent_pressure_admission_development as pressure
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.recurrent_interface_invariance import Reference
from wide_transfer.study import upper_binomial
from wide_transfer.verify import ROOT


LATEST, FILTER = learner.LATEST, learner.FILTER
ARMS = LATEST, FILTER
DIAGNOSIS, CALIBRATION, TRACKING, REFUSAL = current.tasks.MONITOR, earlier.MEMORY_FAMILY, current.tasks.TRACK, current.REFUSAL
FAMILIES = {DIAGNOSIS: current, CALIBRATION: earlier, TRACKING: current, REFUSAL: current}
TARGETS = frozenset(product((DIAGNOSIS, CALIBRATION), ('stationary', 'dynamics')))
SHARDS, STRESS_REPEATS = base.SHARDS, 16
DRAWS, ENGINEERING = tuple(range(2025400, 2025912)), 2025999
LOCK = ROOT / 'wide_transfer/persistent-report-filter-lock.json'
SOURCES = (
    'WIDE_TRANSFER_PERSISTENT_REPORT_FILTER.md', '.github/workflows/wide-transfer-persistent-report-filter.yml',
    'wide_transfer/persistent_report_filter.py', 'wide_transfer/persistent_report_filter_study.py',
    'wide_transfer/exclusive-preview-external-lock.json', 'wide_transfer/exclusive-preview-external-panel-verdict.json',
    'wide_transfer/exclusive-preview-external-information-bounds.csv',
    'wide_transfer/readout-recovery-external-panel-lock.json', 'wide_transfer/readout_decision_selection.py',
)


def laws(family):
    if family == TRACKING:
        return 'stationary', *base.scope.ADVERSE
    return FAMILIES[family].regimes(family)


def episodes(family, law, switch, seed):
    if family == CALIBRATION:
        with patch.multiple(base.scope.panel, TASKS=earlier.TASKS, FAMILIES=earlier.FAMILIES):
            return base.scope.Episodes(family, law, switch, seed)
    return FAMILIES[family].Episodes(family, law, switch, seed)


def reference(world):
    return FAMILIES[world.family].reference(world)


def service_reference(world):
    return Reference(reference(world), learner.token)


def ceiling(family, law):
    return FAMILIES[family].ceiling(family, law)


SERVICE = SimpleNamespace(Episodes=episodes, reference=service_reference, ceiling=ceiling)


def restore(reference, _horizon, rules, *, evidence=False):
    tag, mode, source, mapping = rules[0][0]
    if tag != 'checked_persistent_reports':
        raise ValueError('the payoff check requires a verified report filter')
    return DeadlineController(learner.Policy(reference, source.period, source.commit, source.producer,
                                              source, mapping, mode))


def case(identity):
    family, law, draw = identity
    seed = f'disclosed-persistent-report-filter:{family}:{draw}'
    world = episodes(family, law, 0, f'{seed}:fit')
    header = dict(task=family, family=family, law=law, draw=draw)
    try:
        cap = world.pressure_capability()
        if (cap is None or not world.interface.can_preserve_retreat
                or not base.scope.available_scope(cap.catalogue)):
            return dict(header, arms={arm: dict(refused=True, charged=world.spent) for arm in ARMS})
        baseline, floor = reference(world), world.baseline
        source, discovery, valid, source_trials = learner.acquire(world, baseline, cap, floor, seed)
        mapping, screening, map_trials = (), 0, ()
        if source is not None and valid:
            mapping, screening, valid, map_trials = learner.map_commands(world, baseline, cap, floor, source, seed)
        if world.spent != discovery + screening:
            raise ValueError('the learners must share every authenticated acquisition and binding charge')
    finally:
        world.close()
    outcomes = {}
    with patch.object(entry, 'restore', restore), patch.object(pressure, 'RESET_REPEATS', STRESS_REPEATS):
        for arm in ARMS:
            rules = ((('checked_persistent_reports', arm, source, mapping), ()),) if mapping else ()
            assessed = entry.admit_and_assess(SERVICE, family, law, seed, rules, discovery + screening)
            audit = assessed.pop('audit')
            outcomes[arm] = dict(assessed, valid=valid, status=audit['status'], bank=int(source is not None),
                                 positive=sum(value > floor for _, value, _, _ in map_trials), routes=int(bool(rules)),
                                 source_charge=discovery, screen_charge=screening, reports=len(source.positions) if source else 0,
                                 validation_lift=source.validation_lift if source else None)
    digest = sha256(repr((source, source_trials, mapping, map_trials)).encode()).hexdigest()
    return dict(header, arms=outcomes, source_sha256=digest)


def signature():
    current.lock()
    return {name: harness.file_hash(ROOT / name) for name in SOURCES}


def seal():
    if harness.read_json(LOCK) != signature():
        raise ValueError('the registered persistent report filtering comparison changed')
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
    with patch.multiple(base, UNORDERED=LATEST, REFUSAL=REFUSAL):
        result = base.cell(rows, arm)
    if result['family'] == REFUSAL:
        result['refusal_upper'] = upper_binomial(result['draws'] - result['refused'], result['draws'], .00005)
    else:
        evaluated = [row['arms'][arm] for row in rows]
        result['mean_source_charge'] = mean(row['source_charge'] for row in evaluated)
        result['mean_screen_charge'] = mean(row['screen_charge'] for row in evaluated)
    return result


def verdict(cells):
    evaluated = [row for row in cells if row['arm'] == FILTER and row['family'] != REFUSAL]
    target = [row for row in evaluated if (row['family'], row['law']) in TARGETS]
    refusal = [row for row in cells if row['family'] == REFUSAL]
    gates = dict(
        joint_80=len(target) == len(TARGETS) and all(row['joint_80'] for row in target),
        filter_lift=all(row[f'lift_over_{LATEST}'] >= .08 for row in target),
        scope=all(row['scope_failures'] == 0 for row in evaluated),
        harm=all(row['unconditional_upper'] <= .05 and
                 (row['conditional_upper'] is None or row['conditional_upper'] <= .05) for row in evaluated),
        negative_control=all(row['candidate_draws'] == row['approved'] == 0 for row in evaluated if row['family'] == TRACKING),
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
