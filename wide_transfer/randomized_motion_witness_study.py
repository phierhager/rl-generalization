"""Register a fixed-law test of conditional action response witnesses."""

from functools import partial
from hashlib import sha256
from itertools import product
from statistics import mean
from types import SimpleNamespace
from unittest.mock import patch

from wide_transfer import checked_completion_external as disclosed
from wide_transfer import clock_context_motion as coded
from wide_transfer import clock_context_motion_external as recent
from wide_transfer import randomized_motion_witness as learner
from wide_transfer import randomized_return_rules_study as prior


harness, scope, audit = prior.harness, prior.scope, prior.audit
EMITTER, CHAMBER = recent.tasks.RADIATIVE, disclosed.tasks.CHAMBER
TERNARY, COLORING, REFUSAL = recent.tasks.CODING, recent.tasks.COLORING, recent.REFUSAL
ADVERSE = prior.ADVERSE
LAWS = {EMITTER: ('stationary', 'dynamics', 'objective', 'observation', 'actions', *ADVERSE),
        CHAMBER: ('stationary', 'dynamics', *ADVERSE),
        TERNARY: ('observation',), COLORING: ('actions',), REFUSAL: recent.regimes(REFUSAL)}
FAMILIES = {name: SimpleNamespace(MEMORY_FAMILY=name) for name in LAWS}
ARMS, SHARDS = learner.ARMS, 4
DRAWS, ENGINEERING = tuple(range(2202000, 2202256)), 2201999
FIT_LIMIT, TOTAL = 20000, 30000
TAIL = .05 / (sum(map(len, LAWS.values())) * len(ARMS) * 9)
LOCK = prior.ROOT / 'wide_transfer/randomized-motion-witness-lock.json'
SOURCES = (
    'WIDE_TRANSFER_RANDOMIZED_MOTION_WITNESS_PROTOCOL.md',
    '.github/workflows/wide-transfer-randomized-motion-witness.yml',
    'wide_transfer/randomized_motion_witness.py',
    'wide_transfer/randomized_motion_witness_study.py',
    'wide_transfer/clock-context-motion-external-lock.json',
    'wide_transfer/checked-completion-external-lock.json',
    'wide_transfer/clock-context-motion-lock.json',
    'wide_transfer/clock_context_motion.py',
    'wide_transfer/history_conditioned_control.py',
    'wide_transfer/randomized_return_rules_study.py',
    'wide_transfer/ranking_feature_selection_study.py',
    'wide_transfer/readout_decision_selection.py',
    'wide_transfer/sequential_readout_entry.py',
    'wide_transfer/reset_role_evaluation.py',
    'wide_transfer/guarded-native-requirements.txt',
)
upper = partial(prior.upper_binomial, tail=TAIL)


def matrix(shards=SHARDS):
    return [dict(task=task, law=law, shard=shard)
            for task, laws in LAWS.items() for law, shard in product(laws, range(shards))]


def roster(task, law, shard, engineering=False):
    if task not in LAWS or law not in LAWS[task] or not 0 <= shard < SHARDS:
        raise ValueError('each shard needs a registered family and law')
    draws = (ENGINEERING,) if engineering else DRAWS[shard::SHARDS]
    return [(task, law, draw) for draw in draws]


def assay(panel, family, law, seed, arm):
    world = panel.Episodes(family, law, 0, f'{seed}:fit')
    try:
        capability = world.pressure_capability()
        if capability is None or not world.interface.can_preserve_retreat or not scope.available_scope(capability.catalogue):
            return dict(refused=True, charged=world.spent)
        with patch.object(world, 'discovery_scope', True):
            rules, fitted = learner.nominate(world, panel.reference(world), capability, FIT_LIMIT, seed, arm)
    finally:
        world.close()
    if rules:
        with patch.multiple(prior, design=panel, RELEASE_BUDGET=TOTAL):
            blocked, pressure_charge, evidence = prior.sentinel(family, law, seed, fitted['charge'])
    else:
        blocked, pressure_charge, evidence = None, 0, ()
    with patch.object(audit, 'restore', coded.restore):
        result = audit.admit_and_assess(panel, family, law, seed, rules if blocked is None else (),
                                        fitted['charge'] + pressure_charge)
    if result['charged'] > TOTAL:
        raise ValueError('fit, screen and certificate exceed the charged interaction budget')
    entry = result.pop('audit')
    result.pop('mode')
    return dict(result, fitted=fitted, proposed=bool(rules), sentinel_status=blocked,
                sentinel_losses=sum(item[1] < result['floor'] for item in evidence),
                entry_status=entry['status'], certificate=entry.get('certified_gain'),
                controller_sha256=sha256(repr(rules).encode()).hexdigest(),
                audit_sha256=sha256(repr(entry).encode()).hexdigest())


def case(identity):
    family, law, draw = identity
    panel = disclosed if family == CHAMBER else recent
    seed = f'disclosed-randomized-motion-witness:{family}:{draw}'
    arms = {arm: assay(panel, family, law, seed, arm) for arm in ARMS}
    absolute, witnessed = arms[learner.PULSE_ERROR], arms[learner.WITNESS]
    if absolute.get('proposed') and witnessed.get('proposed'):
        if absolute['controller_sha256'] != witnessed['controller_sha256']:
            raise ValueError('the same pulse survey and policy screen chose different controllers')
    return dict(task=family, family=family, law=law, draw=draw, arms=arms)


def lower(values, radius):
    if any(not -radius <= value <= radius for value in values):
        raise ValueError('the registered interval needs bounded gain or gain difference')
    return radius * prior.paired_lower([value / radius for value in values], TAIL)


def cell(rows, arm):
    family, law = rows[0]['family'], rows[0]['law']
    records = [row['arms'][arm] for row in rows]
    draws = len(records)
    header = dict(family=family, law=law, arm=arm, draws=draws)
    if family == REFUSAL:
        refused = sum(item == dict(refused=True, charged=0) for item in records)
        return dict(header, refused=refused, refusal_upper=upper(draws - refused, draws))

    fits = [item['fitted'] for item in records]
    witnesses = [fit['witness'] for fit in fits if 'witness' in fit]
    placebo = sum(item['placebo'] for item in witnesses)
    active = [item for item in records if item['approved']]
    losses = sum(item['losses'] > 0 for item in active)
    invalid = [fit['status'] in ('invalid_reset', 'protected_loss', 'fit_budget')
               or item['sentinel_status'] == 'mode_mismatch' or item['entry_status'] == 'mode_mismatch'
               for fit, item in zip(fits, records, strict=True)]
    risk = [bad or item['entry_status'] == 'ordinary_loss' or item['losses'] > 0
            for bad, item in zip(invalid, records, strict=True)]
    conditional, unconditional = upper(losses, len(active)), upper(sum(risk), draws)
    safe = conditional is not None and max(conditional, unconditional) <= .05
    offers = [item['offered'] for item in records]
    floor = records[0]['floor']
    panel = disclosed if family == CHAMBER else recent
    paired_radius = .95 / (panel.ceiling(family, law) - floor)
    lifts = {control: lower([value - row['arms'][control]['offered']
                             for value, row in zip(offers, rows, strict=True)], paired_radius)
             for control in (learner.BURST, learner.PULSE_ERROR)}
    gain = lower(offers, 1.)
    usable = [fit for fit in fits if 'final' in fit]
    return dict(header, offered_gain=mean(offers), gain_lower=gain,
                lift_lower_burst=lifts[learner.BURST], lift_lower_pulse=lifts[learner.PULSE_ERROR],
                joint_80=safe and gain >= .80, joint_90=safe and gain >= .90,
                roles_and_motion=sum('final' in fit for fit in fits),
                validated=sum(fit['status'] == 'validated' for fit in fits),
                predicted_error=mean(fit['final'] for fit in usable) if usable else None,
                command_blind_error=mean(fit['blind_final'] for fit in usable) if usable else None,
                pulse_checks=len(witnesses), positive_witnesses=sum(item['supported'] for item in witnesses),
                placebo_passes=placebo, placebo_upper=upper(placebo, draws) if arm == learner.WITNESS else None,
                mean_instruments=mean(item['pulses'] for item in witnesses) if witnesses else None,
                proposed=sum(item['proposed'] for item in records), released=len(active),
                activity_upper=upper(len(active), draws), loss_draws=losses, invalid_draws=sum(invalid),
                sentinel_rejections=sum(bool(item['sentinel_status']) for item in records),
                sentinel_loss_draws=sum(item['sentinel_losses'] > 0 for item in records),
                conditional_upper=conditional, unconditional_upper=unconditional,
                mean_released_raw_gain=mean(item['raw_gain'] for item in active) if active else None,
                max_fit_charge=max(fit['charge'] for fit in fits),
                max_preassessment_charge=max(item['charged'] for item in records),
                mean_preassessment_charge=mean(item['charged'] for item in records))


def verdict(cells):
    primary = {(row['family'], row['law']): row for row in cells if row['arm'] == learner.WITNESS}
    ordinary = [row for (family, law), row in primary.items() if family != REFUSAL and law not in ADVERSE]
    adverse = [row for (family, law), row in primary.items() if family != REFUSAL and law in ADVERSE]
    radiative = [primary[EMITTER, law] for law in ('stationary', 'dynamics')]
    chamber = [primary[CHAMBER, law] for law in ('stationary', 'dynamics')]
    gates = dict(
        radiative_response=all(row['positive_witnesses'] >= .9 * row['draws'] for row in radiative),
        radiative_joint_80=all(row['joint_80'] for row in radiative),
        radiative_lift=all(row['lift_lower_burst'] >= .10 and row['lift_lower_pulse'] >= .05 for row in radiative),
        chamber_preservation=all(row['lift_lower_burst'] >= -.05 for row in chamber),
        placebo=all(row['placebo_upper'] <= .05 for row in (*ordinary, *adverse)),
        ordinary_harm=all(row['unconditional_upper'] <= .05
                          and (row['conditional_upper'] is None or row['conditional_upper'] <= .05) for row in ordinary),
        adverse_abstention=all(row['activity_upper'] <= .05 and row['unconditional_upper'] <= .05 for row in adverse),
        scope_and_budget=all(row['invalid_draws'] == 0 and row['max_fit_charge'] <= FIT_LIMIT
                             and row['max_preassessment_charge'] <= TOTAL for row in (*ordinary, *adverse)),
        refusal=all(row['refused'] == row['draws'] and row['refusal_upper'] <= .05
                    for (family, _), row in primary.items() if family == REFUSAL),
    )
    return dict(passed=all(gates.values()), gates=gates, ordinary_joint_80=sum(row['joint_80'] for row in ordinary),
                ordinary_joint_90=sum(row['joint_90'] for row in ordinary))


TRIAL = SimpleNamespace(FAMILIES=FAMILIES, ARMS=ARMS, matrix=matrix, case=case)


def registration():
    recent.lock()
    disclosed.lock()
    return patch.multiple(harness, SHARDS=SHARDS, LOCK=LOCK, SOURCES=SOURCES, trial=TRIAL,
                          roster=roster, cell=cell, verdict=verdict)


if __name__ == '__main__':
    with patch.multiple(prior, registration=registration, matrix=matrix):
        prior.main()
