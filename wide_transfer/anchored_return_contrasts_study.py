"""Register paired refinement of policies using local counterfactual trials."""

from hashlib import sha256
from itertools import product
from statistics import mean
from types import SimpleNamespace
from unittest.mock import patch

from wide_transfer import anchored_return_contrasts as learner
from wide_transfer import randomized_return_rules_study as previous


design, scope, audit, harness = previous.design, previous.scope, previous.audit, previous.harness
PREVIOUS_REGISTRATION = previous.registration
FAMILIES, ADVERSE, SHARDS = previous.FAMILIES, previous.ADVERSE, previous.SHARDS
ARMS = learner.ARMS
DRAWS, ENGINEERING = tuple(range(2197000, 2197256)), 2196999
TOTAL = 42000
LOCK = previous.ROOT / 'wide_transfer/anchored-return-contrasts-lock.json'
SOURCES = (
    'WIDE_TRANSFER_ANCHORED_RETURN_CONTRASTS_PROTOCOL.md',
    '.github/workflows/wide-transfer-anchored-return-contrasts.yml',
    'wide_transfer/anchored_return_contrasts.py',
    'wide_transfer/anchored_return_contrasts_study.py',
    'wide_transfer/randomized-return-rules-lock.json',
)


def matrix(shards=SHARDS):
    return [dict(task=family, law=law, shard=shard) for family in FAMILIES
            for law, shard in product(previous.laws(family), range(shards))]


def roster(task, law, shard, engineering=False):
    if task not in FAMILIES or law not in previous.laws(task) or not 0 <= shard < SHARDS:
        raise ValueError('each task, law and shard needs a registered identity')
    return [(task, law, draw) for draw in ((ENGINEERING,) if engineering else DRAWS[shard::SHARDS])]


def collect(family, law, seed, program, encoding, arm):
    world = design.Episodes(family, law, 0, f'{seed}:refinement')
    try:
        with patch.object(world, 'discovery_scope', True):
            return learner.refine(world, design.reference(world), world.pressure_capability(),
                                  program, encoding, seed, arm)
    finally:
        world.close()


def fit(family, law, seed):
    world = design.Episodes(family, law, 0, f'{seed}:initial')
    try:
        cap = world.pressure_capability()
        if cap is None or not world.interface.can_preserve_retreat or not scope.available_scope(cap.catalogue):
            if world.spent:
                raise ValueError('an unqualified interface must refuse at zero spend')
            return None
        with patch.object(world, 'discovery_scope', True):
            return learner.fit_initial(world, design.reference(world), cap, previous.FIT_BUDGET, seed, world.baseline)
    finally:
        world.close()


def case(identity):
    family, law, draw = identity
    seed = f'disclosed-anchored-contrasts:{family}:{draw}'
    row = dict(family=family, task=family, law=law, draw=draw)
    fitted = fit(family, law, seed)
    if fitted is None:
        return dict(row, arms={arm: dict(refused=True, charged=0) for arm in ARMS})
    program, encoder, common = fitted
    candidates = {learner.INCUMBENT: (program, dict(charge=0, status='complete', chosen=False))}
    for arm in (learner.UNIFORM, learner.ANCHORED):
        candidates[arm] = collect(family, law, seed, program, encoder, arm)
    most_spent = common['charge'] + max(details['charge'] for _, details in candidates.values())
    with patch.object(previous, 'RELEASE_BUDGET', TOTAL):
        pressure = previous.sentinel(family, law, seed, most_spent) if any(rules for rules, _ in candidates.values()) else (None, 0, ())

    outcomes = {}
    with patch.object(audit, 'restore', learner.restore):
        for arm, (rules, details) in candidates.items():
            blocked, charge, receipts = pressure if rules else (None, 0, ())
            result = audit.admit_and_assess(design, family, law, seed, rules if blocked is None else (),
                                            common['charge'] + details['charge'] + charge)
            record = result.pop('audit')
            if result['charged'] > TOTAL:
                raise ValueError('bill every pre-assessment reset within the registered budget')
            outcomes[arm] = dict(result, proposed=bool(rules), refinement=details, sentinel_status=blocked,
                                 sentinel_raw_losses=sum(receipt[1] < result['floor'] for receipt in receipts),
                                 entry_status=record['status'], entry_trials=len(record.get('entry_evidence', ())),
                                 candidate_sha256=sha256(repr(rules).encode()).hexdigest(),
                                 audit_sha256=sha256(repr(record).encode()).hexdigest())
    return dict(row, initial=common, arms=outcomes)


def cell(rows, arm):
    family, law = rows[0]['family'], rows[0]['law']
    n = len(rows)
    outcomes = [row['arms'][arm] for row in rows]
    header = dict(family=family, law=law, arm=arm, draws=n)

    def upper(events, total):
        return previous.upper_binomial(events, total, previous.TAIL)

    if family == design.REFUSAL:
        refused = sum(outcome == dict(refused=True, charged=0) for outcome in outcomes)
        return dict(header, refused=refused, refusal_upper=upper(n - refused, n))

    active = [outcome for outcome in outcomes if outcome['approved']]
    harmed = sum(bool(outcome['losses']) for outcome in active)
    unsafe, invalid = [], []
    for row, outcome in zip(rows, outcomes, strict=True):
        status = outcome['refinement']['status']
        bad = row['initial']['status'] != 'complete' or status in ('invalid_reset', 'protected_loss')
        mismatch = outcome['sentinel_status'] == 'mode_mismatch' or outcome['entry_status'] == 'mode_mismatch'
        invalid.append(bad or mismatch)
        unsafe.append(bad or mismatch or bool(outcome['losses']) or outcome['entry_status'] == 'ordinary_loss')
    conditional, unconditional = upper(harmed, len(active)), upper(sum(unsafe), n)
    safe = conditional is not None and max(conditional, unconditional) <= .05
    values = [outcome['offered'] for outcome in outcomes]
    lower = previous.mean_lower(values, 1.)
    radius = .95 / (design.ceiling(family, law) - outcomes[0]['floor'])

    def lift(other):
        return previous.mean_lower([value - row['arms'][other]['offered']
                                    for value, row in zip(values, rows, strict=True)], radius)

    return dict(header, offered_gain=mean(values), gain_lower=lower, lift_over_uniform=lift(learner.UNIFORM),
                lift_over_incumbent=lift(learner.INCUMBENT), joint_80=safe and lower >= .8, joint_90=safe and lower >= .9,
                proposed=sum(outcome['proposed'] for outcome in outcomes),
                refined=sum(outcome['refinement']['chosen'] for outcome in outcomes), admitted=len(active),
                refined_admitted=sum(outcome['refinement']['chosen'] for outcome in active),
                baseline_only=sum(outcome['refinement']['status']=='initial_evidence_unresolved' for outcome in outcomes),
                conditional_upper=conditional, unconditional_upper=unconditional, adverse_active_upper=upper(len(active), n),
                operating_loss_draws=harmed, invalid_draws=sum(invalid),
                protected_sentinel_losses=sum(bool(outcome['sentinel_raw_losses']) for outcome in outcomes),
                exact_pressure_declines=sum(outcome['entry_status']=='probe_loss' for outcome in outcomes),
                preassessment_charge=mean(outcome['charged'] for outcome in outcomes),
                refinement_charge=mean(outcome['refinement']['charge'] for outcome in outcomes),
                active_raw_gain=mean(outcome['raw_gain'] for outcome in active) if active else None)


def verdict(cells):
    primary = [row for row in cells if row['arm'] == learner.ANCHORED and row['family'] != design.REFUSAL]
    adverse = [row for row in primary if row['law'] in ADVERSE]
    ordinary = [row for row in primary if row['law'] not in ADVERSE]
    nominated = [row for row in ordinary if row['law'] == design.NOMINATIONS[row['family']]]
    improving = [row for row in nominated if row['family'] != design.tasks.FRACTURE]
    queue = [row for row in ordinary if row['family'] == design.tasks.FRACTURE]
    gates = dict(
        continuation_lift=sum(row['lift_over_uniform'] >= .10 for row in improving) >= 2,
        incumbent_lift=any(row['lift_over_incumbent'] >= .10 for row in improving),
        near_oracle=any(row['joint_80'] for row in improving),
        queue_preservation=all(row['lift_over_incumbent'] >= -.05 for row in queue),
        ordinary_harm=all(row['unconditional_upper'] <= .05
                          and (row['conditional_upper'] is None or row['conditional_upper'] <= .05) for row in ordinary),
        adverse_abstention=all(row['adverse_active_upper'] <= .05 and row['unconditional_upper'] <= .05 for row in adverse),
        scope_and_cost=all(row['invalid_draws'] == 0 and row['preassessment_charge'] <= TOTAL for row in primary),
        refusal=all(row['refused'] == row['draws'] and row['refusal_upper'] <= .05
                    for row in cells if row['family'] == design.REFUSAL),
    )
    return dict(gates=gates, passed=all(gates.values()), ordinary_joint_80=sum(row['joint_80'] for row in ordinary),
                ordinary_joint_90=sum(row['joint_90'] for row in ordinary))


TRIAL = SimpleNamespace(FAMILIES=FAMILIES, ARMS=ARMS, matrix=matrix, case=case)


def registration():
    with PREVIOUS_REGISTRATION():
        harness.seal()
    return patch.multiple(harness, SHARDS=SHARDS, LOCK=LOCK, SOURCES=SOURCES, trial=TRIAL,
                          roster=roster, cell=cell, verdict=verdict)


if __name__ == '__main__':
    with patch.multiple(previous, registration=registration, matrix=matrix):
        previous.main()
