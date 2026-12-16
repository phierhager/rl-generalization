"""Register a fixed-law development assay of randomized delayed action responses."""

from functools import partial
from hashlib import sha256
from itertools import product
from statistics import mean
from types import SimpleNamespace
from unittest.mock import patch

from wide_transfer import delayed_motion_witness as learner
from wide_transfer import randomized_motion_transfer_external as disclosed
from wide_transfer import randomized_motion_witness_study as fixed


harness, prior = fixed.harness, fixed.prior
SHEAR, CLOCKS, PACKING = disclosed.tasks.SHEAR, disclosed.tasks.COMPETING, disclosed.tasks.PACKING
EMITTER, REFUSAL, ADVERSE = fixed.EMITTER, disclosed.REFUSAL, fixed.ADVERSE
LAWS = {SHEAR: disclosed.regimes(SHEAR), EMITTER: ('stationary', 'dynamics', *ADVERSE),
        CLOCKS: ('observation',), PACKING: ('actions',), REFUSAL: disclosed.regimes(REFUSAL)}
FAMILIES = {name: SimpleNamespace(MEMORY_FAMILY=name) for name in LAWS}
REFERENCE, ONE_STEP, PRIMARY = 'preceding_pulse', 'window_one_step', 'window_lag_selected'
ARMS, SHARDS = (REFERENCE, ONE_STEP, PRIMARY), 4
DRAWS, ENGINEERING = tuple(range(2212000, 2212256)), 2211999
FIT_LIMIT, TOTAL = fixed.FIT_LIMIT, fixed.TOTAL
TAIL = .05 / (sum(map(len, LAWS.values())) * len(ARMS) * 9)
LOCK = prior.ROOT / 'wide_transfer/delayed-motion-witness-lock.json'
SOURCES = (
    'WIDE_TRANSFER_DELAYED_MOTION_WITNESS_PROTOCOL.md',
    '.github/workflows/wide-transfer-delayed-motion-witness.yml',
    'wide_transfer/delayed_motion_witness.py',
    'wide_transfer/delayed_motion_witness_study.py',
    'wide_transfer/randomized-motion-transfer-external-lock.json',
    'wide_transfer/randomized-motion-transfer-external-panel-verdict.json',
    'wide_transfer/randomized-motion-witness-lock.json',
    'wide_transfer/randomized_return_rules_study.py',
    'wide_transfer/ranking_feature_selection_study.py',
    'wide_transfer/clock_context_motion.py',
    'wide_transfer/clock_context_motion_external.py',
    'wide_transfer/evidence_selected_control.py',
    'wide_transfer/history_conditioned_control.py',
    'wide_transfer/guarded-native-requirements.txt',
)
upper = partial(prior.upper_binomial, tail=TAIL)


def matrix(shards=SHARDS):
    return [dict(task=family, law=law, shard=shard) for family, laws in LAWS.items()
            for law, shard in product(laws, range(shards))]


def roster(family, law, shard, engineering=False):
    if family not in LAWS or law not in LAWS[family] or not 0 <= shard < SHARDS:
        raise ValueError('choose a registered family, law and shard')
    draws = (ENGINEERING,) if engineering else DRAWS[shard::SHARDS]
    return [(family, law, draw) for draw in draws]


def panel(family):
    return fixed.recent if family == EMITTER else disclosed


def assay(design, family, law, seed, arm):
    world = design.Episodes(family, law, 0, f'{seed}:fit')
    try:
        capability = world.pressure_capability()
        if capability is None or not world.interface.can_preserve_retreat or not fixed.scope.available_scope(capability.catalogue):
            return dict(refused=True, charged=world.spent)
        reference = design.reference(world)
        with patch.object(world, 'discovery_scope', True):
            if arm == REFERENCE:
                rules, fit = fixed.learner.nominate(world, reference, capability, FIT_LIMIT, seed, fixed.learner.WITNESS)
            else:
                lags = (1,) if arm == ONE_STEP else learner.LAGS
                rules, fit = learner.nominate(world, reference, capability, FIT_LIMIT, seed, lags)
    finally:
        world.close()
    if rules:
        with patch.multiple(prior, design=design, RELEASE_BUDGET=TOTAL):
            blocked, pressure_charge, evidence = prior.sentinel(family, law, seed, fit['charge'])
    else:
        blocked, pressure_charge, evidence = None, 0, ()
    with patch.object(fixed.audit, 'restore', learner.restore):
        result = fixed.audit.admit_and_assess(design, family, law, seed, rules if blocked is None else (),
                                              fit['charge'] + pressure_charge)
    if result['charged'] > TOTAL:
        raise ValueError('all discovery, pressure checks and certificates must fit the common budget')
    entry = result.pop('audit')
    result.pop('mode')
    return dict(result, fitted=fit, proposed=bool(rules), sentinel_status=blocked,
                sentinel_losses=sum(row[1] < result['floor'] for row in evidence),
                entry_status=entry['status'], certificate=entry.get('certified_gain'),
                controller_sha256=sha256(repr(rules).encode()).hexdigest(),
                audit_sha256=sha256(repr(entry).encode()).hexdigest())


def case(identity):
    family, law, draw = identity
    design = panel(family)
    seed = f'disclosed-delayed-motion-witness:{family}:{draw}'
    results = {arm: assay(design, family, law, seed, arm) for arm in ARMS}
    one, lags = (results[arm] for arm in (ONE_STEP, PRIMARY))
    if one.get('fitted', {}).get('survey_sha256') != lags.get('fitted', {}).get('survey_sha256'):
        raise ValueError('the two window arms must share the matched survey')
    return dict(task=family, family=family, law=law, draw=draw, arms=results)


def lower(values, radius):
    if any(abs(value) > radius for value in values):
        raise ValueError('registered gain bounds require bounded values')
    return radius * prior.paired_lower([value / radius for value in values], TAIL)


def cell(rows, arm):
    family, law = rows[0]['family'], rows[0]['law']
    records = [row['arms'][arm] for row in rows]
    draws = len(records)
    header = dict(family=family, law=law, arm=arm, draws=draws)
    if family == REFUSAL:
        refused = sum(record == dict(refused=True, charged=0) for record in records)
        return dict(header, refused=refused, refusal_upper=upper(draws - refused, draws))
    fits = [record['fitted'] for record in records]
    active = [record for record in records if record['approved']]
    gains = [record['offered'] for record in records]
    losses = sum(record['losses'] > 0 for record in active)
    invalid = [fit['status'] in ('invalid_reset', 'protected_loss', 'fit_budget')
               or record['sentinel_status'] == 'mode_mismatch' or record['entry_status'] == 'mode_mismatch'
               for fit, record in zip(fits, records, strict=True)]
    risk = [bad or record['losses'] > 0 or record['entry_status'] == 'ordinary_loss'
            for bad, record in zip(invalid, records, strict=True)]
    base = records[0]['floor']
    radius = .95 / (panel(family).ceiling(family, law) - base)
    lifts = {control: lower([gain - row['arms'][control]['offered']
                             for gain, row in zip(gains, rows, strict=True)], radius)
             for control in (REFERENCE, ONE_STEP)}
    marginal, conditional = upper(sum(risk), draws), upper(losses, len(active))
    safe = conditional is not None and max(marginal, conditional) <= .05
    gain = lower(gains, 1.)
    placebo = sum(fit.get('witness', {}).get('placebo', False) for fit in fits)
    witnessed = [fit for fit in fits if fit.get('witness', {}).get('supported')]
    return dict(header, offered_gain=mean(gains), gain_lower=gain,
                lift_lower_preceding=lifts[REFERENCE], lift_lower_one_step=lifts[ONE_STEP],
                joint_80=safe and gain >= .80, joint_90=safe and gain >= .90,
                selected_lag_1=sum(fit.get('lag') == 1 for fit in fits),
                selected_lag_2=sum(fit.get('lag') == 2 for fit in fits),
                selected_lag_3=sum(fit.get('lag') == 3 for fit in fits),
                selected_lag_4=sum(fit.get('lag') == 4 for fit in fits),
                valid_witnesses=sum(fit['status'] == 'validated' for fit in fits),
                delayed_witnesses=sum(fit['lag'] > 1 for fit in witnessed if 'lag' in fit),
                placebo_passes=placebo, placebo_upper=upper(placebo, draws),
                proposed=sum(record['proposed'] for record in records), released=len(active),
                activity_upper=upper(len(active), draws), conditional_upper=conditional, unconditional_upper=marginal,
                loss_draws=losses, invalid_draws=sum(invalid),
                pressure_rejections=sum(bool(record['sentinel_status']) for record in records),
                max_fit_charge=max(fit['charge'] for fit in fits),
                max_total_charge=max(record['charged'] for record in records),
                mean_total_charge=mean(record['charged'] for record in records))


def verdict(cells):
    primary = {(row['family'], row['law']): row for row in cells if row['arm'] == PRIMARY}
    ordinary = [row for (family, law), row in primary.items() if family != REFUSAL and law not in ADVERSE]
    adverse = [row for (family, law), row in primary.items() if family != REFUSAL and law in ADVERSE]
    safety = [row for row in primary.values() if row['family'] != REFUSAL]
    shear = [primary[SHEAR, law] for law in ('stationary', 'dynamics')]
    emitter = [primary[EMITTER, law] for law in ('stationary', 'dynamics')]
    gates = dict(
        delayed_response=all(row['delayed_witnesses'] >= .75 * row['draws'] for row in shear),
        paired_lift=all(row['lift_lower_one_step'] >= .10 and row['lift_lower_preceding'] >= .10 for row in shear),
        shear_joint_80=all(row['joint_80'] for row in shear),
        emitter_preservation=all(row['lift_lower_preceding'] >= -.05 for row in emitter),
        unrelated_preservation=all(primary[family, law]['lift_lower_preceding'] >= -.05
                                    for family, law in ((CLOCKS, 'observation'), (PACKING, 'actions'))),
        placebo=all(row['placebo_upper'] <= .05 for row in safety),
        measured_harm=all(row['unconditional_upper'] <= .05 and
                          (row['conditional_upper'] is None or row['conditional_upper'] <= .05) for row in safety),
        adverse_abstention=all(row['activity_upper'] <= .05 for row in adverse),
        scope_and_budget=all(row['invalid_draws'] == 0 and row['max_fit_charge'] <= FIT_LIMIT
                             and row['max_total_charge'] <= TOTAL for row in safety),
        refusal=all(row['refused'] == row['draws'] and row['refusal_upper'] <= .05
                    for row in cells if row['family'] == REFUSAL),
    )
    return dict(gates=gates, passed=all(gates.values()), ordinary_joint_80=sum(row['joint_80'] for row in ordinary),
                ordinary_joint_90=sum(row['joint_90'] for row in ordinary))


TRIAL = SimpleNamespace(FAMILIES=FAMILIES, ARMS=ARMS, matrix=matrix, case=case)


def registration():
    disclosed.lock()
    fixed.recent.lock()
    return patch.multiple(harness, SHARDS=SHARDS, LOCK=LOCK, SOURCES=SOURCES, trial=TRIAL,
                          roster=roster, cell=cell, verdict=verdict)


if __name__ == '__main__':
    with patch.multiple(prior, registration=registration, matrix=matrix):
        prior.main()
