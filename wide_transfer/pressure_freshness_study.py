"""Compare stale pressure evidence with a charged renewal schedule after hidden edits."""

from itertools import product
from random import Random
from statistics import mean
from types import SimpleNamespace
from unittest.mock import patch

from wide_transfer import circular_field_feedback_study as geometry
from wide_transfer import persistent_report_external_panel as phase
from wide_transfer import pressure_freshness as learner
from wide_transfer import recurrent_pressure_admission_development as audit
from wide_transfer import sequential_readout_entry as admission
from wide_transfer import source_geometry_external_panel as rotors
from wide_transfer.local_effect_composition_study import bounded_lower
from wide_transfer.panel import REGIMES
from wide_transfer.study import upper_binomial
from wide_transfer.verify import ROOT


base, harness, cli = geometry.base, geometry.harness, geometry.cli
ROTORS, PHASE, REFUSAL = rotors.tasks.ROTORS, phase.tasks.PHASE, rotors.REFUSAL
FAMILIES = {ROTORS: rotors, PHASE: phase, REFUSAL: rotors}
ARMS = learner.ARMS
SHARDS, SOURCE_RESETS, EARLY, WINDOW = 4, 86, 4096, 8192
CHANGE_RANGE, TAIL = (2501, 3653), .00005
DRAWS, ENGINEERING = tuple(range(2034400, 2034912)), 2034399
LOCK = ROOT/'wide_transfer/pressure-freshness-lock.json'
SOURCES = (
    'WIDE_TRANSFER_PRESSURE_FRESHNESS.md', '.github/workflows/wide-transfer-pressure-freshness.yml',
    'wide_transfer/pressure_freshness.py', 'wide_transfer/pressure_freshness_study.py',
    'wide_transfer/source-geometry-external-lock.json', 'wide_transfer/source-geometry-external-panel-verdict.json',
    'wide_transfer/source-geometry-external-loss-replays.csv', 'wide_transfer/circular-field-feedback-lock.json',
)


def laws(family):
    return FAMILIES[family].regimes(family)


def reference(family, world):
    return base.Reference(FAMILIES[family].reference(world),
                          lambda observation: observation[0] if isinstance(observation, tuple) else observation)


def fit_archive(family, law, seed):
    design = FAMILIES[family]
    world = design.Episodes(family, law if family == REFUSAL else 'stationary', 0, f'{seed}:fit')
    records = []
    previous = base.planning.fit

    def capture(evidence, retreat):
        records.extend(evidence)
        return previous(evidence, retreat)

    try:
        cap = world.pressure_capability()
        if cap is None or not world.interface.can_preserve_retreat or not base.scope.available_scope(cap.catalogue):
            return None, None, dict(refused=True, charged=world.spent)
        with patch.object(base, 'RESETS', SOURCE_RESETS), patch.object(base.planning, 'fit', capture):
            _, proof = base.candidates(world, cap, seed)
        commands = tuple(sorted(set(cap.allowed_commands) - {world.interface.fallback}))
        program, checks = geometry.feedback.fit(records, commands)
        paid_fit = world.spent
    finally:
        world.close()
    if not program:
        return (), None, dict(proof, **checks, admission='proposal_missing', fit_charge=paid_fit,
                              entry_charge=0, initial_scope_failure=not proof['valid'], initial_raw_loss=not proof['valid'])

    world = design.Episodes(family, 'stationary', 0, f'{seed}:entry')
    try:
        cap = world.pressure_capability()
        proposals = (0., geometry.base.TAG, ((('checked_circular_coordinates', 'wrapped', program), ()),))
        checked = base.CheckedTrials(base.EvidenceEpisodes(world, world.read_before_action))
        with (patch.object(audit, 'RESET_REPEATS', geometry.STRESS_REPEATS), patch.object(audit, 'control', geometry.restore)):
            approved, record = admission.short_admission(world, checked, reference(family, world), cap, proposals,
                                                         world.baseline, lambda _: world.raw, seed,
                                                         reset=base.authenticated_reset)
            admission.verify_admission(record, cap, world.baseline, world.interface.horizon + 1, seed)
        anchor = approved[2] if approved else None
        return program, anchor, dict(proof, **checks, admission=record['status'], fit_charge=paid_fit,
                                    entry_charge=world.spent, initial_scope_failure=record['status'] == 'mode_mismatch',
                                    initial_raw_loss=record['status'] == 'ordinary_loss')
    finally:
        world.close()


def summarize(record, family, law, change):
    design = FAMILIES[family]
    floor = design.floor(family, law)
    width = design.ceiling(family, law) - floor
    cutoff = change + WINDOW
    entries = record['entries']
    withdrawal = record['withdrawal']
    operational = [row for row in entries if row[3] and row[6] and row[5] is not None and row[2] is not None]
    after = [row for row in operational if change <= row[2] <= cutoff]
    gain, exposed_time = 0., 0
    for start, finish, confirmed, _, _, raw, _, _ in operational:
        duration = max(0, min(finish, cutoff) - max(start, change))
        exposed_time += duration
        if confirmed <= cutoff:
            gain += duration*(raw - floor)/width
    return dict(timely=withdrawal is not None and withdrawal <= change + EARLY,
                pre_edit_withdrawal=withdrawal is not None and withdrawal < change,
                false_alarm=withdrawal is not None and law == 'stationary',
                withdrawal=withdrawal, cause=record['cause'], conditionally_exposed=bool(after),
                operational_loss=any(row[5] < floor for row in after),
                operational_loss_all=any(row[5] < floor for row in operational), paid_loss=record['paid_loss'],
                scope_failure=record['cause'] in ('contract', 'mode_mismatch'),
                post_exposure_share=exposed_time/WINDOW, charge=record['spent'], gain=gain/WINDOW,
                renewal_attempts=sum(row[-1] for row in entries),
                renewal_charge=sum(row[1] - row[0] for row in entries if row[-1]))


def case(identity):
    family, law, draw = identity
    seed = f'disclosed-pressure-freshness:{family}:{draw}'
    header = dict(task=family, family=family, law=law, draw=draw)
    model, anchor, fit = fit_archive(family, law, seed)
    if model is None:
        return dict(header, arms=dict.fromkeys(ARMS, fit))
    switch = Random(f'pressure-age-edit:{seed}').randint(*CHANGE_RANGE)
    results = {}
    for arm in ARMS:
        record = dict(entries=(), withdrawal=None, cause=None, paid_loss=False, spent=0)
        if anchor is not None:
            world = FAMILIES[family].Episodes(family, law, switch, f'{seed}:service')
            try:
                safe = reference(family, world)
                actor = base.DeadlineController(geometry.feedback.Policy(safe, model, evidence=True))
                record = learner.serve(world, safe, actor, anchor, seed, arm == learner.RENEW)
            finally:
                world.close()
        results[arm] = summarize(record, family, law, switch)
    return dict(header, change=switch, archive=fit, admitted=anchor is not None, arms=results)


def signature():
    rotors.lock()
    phase.lock()
    geometry.seal()
    return {name: harness.file_hash(ROOT/name) for name in SOURCES}


def seal():
    if harness.read_json(LOCK) != signature():
        raise ValueError('the registered pressure renewal comparison changed')
    return harness.file_hash(LOCK)


def matrix(shards=SHARDS):
    seal()
    return [dict(task=family, law=law, shard=shard) for family in sorted(FAMILIES)
            for law, shard in product(laws(family), range(shards))]


def roster(family, law, shard, engineering=False):
    if family not in FAMILIES or law not in laws(family) or not 0 <= shard < SHARDS:
        raise ValueError('the record requires the registered family, law and shard')
    selected = (ENGINEERING,) if engineering else DRAWS[shard::SHARDS]
    return [(family, law, draw) for draw in selected]


def cell(rows, arm):
    family, law = rows[0]['family'], rows[0]['law']
    n = len(rows)
    records = [row['arms'][arm] for row in rows]
    report = dict(family=family, law=law, draws=n, arm=arm)
    if family == REFUSAL:
        refused = sum(record == dict(refused=True, charged=0) for record in records)
        return dict(report, refused=refused, refusal_upper=upper_binomial(n - refused, n, TAIL))
    control = [row['arms'][learner.BASELINE] for row in rows]
    exposed = sum(record['conditionally_exposed'] for record in records)
    losses = sum(record['operational_loss'] for record in records)
    unconditional = sum(record['operational_loss_all'] or record['paid_loss'] or record['scope_failure']
                        or row['archive']['initial_scope_failure'] or row['archive']['initial_raw_loss']
                        for record, row in zip(records, rows, strict=True))
    return dict(report, initially_admitted=sum(row['admitted'] for row in rows),
                exposed=exposed, operational_losses=losses, paid_losses=sum(record['paid_loss'] for record in records),
                scope_failures=sum(record['scope_failure'] or row['archive']['initial_scope_failure']
                                   for record, row in zip(records, rows, strict=True)),
                conditional_upper=upper_binomial(losses, exposed, TAIL) if exposed else None,
                unconditional_upper=upper_binomial(unconditional, n, TAIL),
                false_alarm_upper=upper_binomial(sum(item['false_alarm'] for item in records), n, TAIL),
                timely_withdrawal=mean(item['timely'] for item in records),
                pre_edit_withdrawals=sum(item['pre_edit_withdrawal'] for item in records),
                timely_lift=bounded_lower([int(i['timely']) - int(j['timely']) for i, j in zip(records, control, strict=True)]),
                exposure_saved_lower=bounded_lower([j['post_exposure_share'] - i['post_exposure_share']
                                                   for i, j in zip(records, control, strict=True)]),
                gain=mean(record['gain'] for record in records),
                gain_lift=bounded_lower([i['gain'] - j['gain'] for i, j in zip(records, control, strict=True)]),
                mean_renewal_charge=mean(record['renewal_charge'] for record in records),
                renewal_withdrawals=sum(record['cause'] == 'renewal_loss' for record in records))


def verdict(cells):
    candidate = [row for row in cells if row['arm'] == learner.RENEW and row['family'] != REFUSAL]
    ordinary = [row for row in candidate if row['law'] in REGIMES]
    target = [row for row in candidate if row['family'] == ROTORS and row['law'] not in REGIMES]
    controls = [row for row in cells if row['family'] == REFUSAL]
    gates = dict(initial_support=len(target) == 2 and all(row['initially_admitted'] >= .60*row['draws'] for row in target),
                 timely=all(row['timely_lift'] >= .10 for row in target),
                 reduce_exposure=all(row['exposure_saved_lower'] >= .05 for row in target),
                 harm=all(row['unconditional_upper'] <= .05 and
                          (row['conditional_upper'] is None or row['conditional_upper'] <= .05) for row in candidate),
                 preservation=all(row['gain_lift'] >= -.05 for row in ordinary),
                 stationary_alarms=all(row['false_alarm_upper'] <= .05 for row in ordinary if row['law'] == 'stationary'),
                 scope=all(row['scope_failures'] == 0 for row in candidate),
                 refusal=all(row['refused'] == row['draws'] and row['refusal_upper'] <= .05 for row in controls))
    return dict(gates=gates, passed=all(gates.values()))


TRIAL = SimpleNamespace(FAMILIES={family: SimpleNamespace(MEMORY_FAMILY=family) for family in FAMILIES},
                        ARMS=ARMS, matrix=matrix, case=case)


def registration():
    return patch.multiple(harness, SHARDS=SHARDS, trial=TRIAL, seal=seal, roster=roster, cell=cell, verdict=verdict)


if __name__ == '__main__':
    with patch.object(cli, 'registration', registration):
        cli.main()
