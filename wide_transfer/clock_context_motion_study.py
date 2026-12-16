"""Register a comparison of common and contextual targets in learned motion."""

from hashlib import sha256
from itertools import product
from statistics import mean
from types import SimpleNamespace
from unittest.mock import patch

from wide_transfer import clock_context_motion as learner
from wide_transfer import randomized_return_rules_study as previous


design, scope, audit, harness = previous.design, previous.scope, previous.audit, previous.harness
PREVIOUS_REGISTRATION = previous.registration
FAMILIES, ADVERSE, ARMS, SHARDS = previous.FAMILIES, previous.ADVERSE, learner.ARMS, previous.SHARDS
CHAMBER = design.tasks.CHAMBER
DRAWS, ENGINEERING = tuple(range(2198000, 2198256)), 2197999
FIT_LIMIT, TOTAL = 20000, 30000
TAIL = .05 / (21 * len(ARMS) * 8)
LOCK = previous.ROOT / 'wide_transfer/clock-context-motion-lock.json'
SOURCES = (
    'WIDE_TRANSFER_CLOCK_CONTEXT_MOTION_PROTOCOL.md',
    '.github/workflows/wide-transfer-clock-context-motion.yml',
    'wide_transfer/clock_context_motion.py',
    'wide_transfer/clock_context_motion_study.py',
    'wide_transfer/randomized-return-rules-lock.json',
    'wide_transfer/history_conditioned_control.py',
    'wide_transfer/projected_delayed_control.py',
)


def laws(family):
    return design.regimes(family) if family == CHAMBER else previous.laws(family)


def matrix(shards=SHARDS):
    return [dict(task=family, law=law, shard=shard) for family in FAMILIES
            for law, shard in product(laws(family), range(shards))]


def roster(task, law, shard, engineering=False):
    if task not in FAMILIES or law not in laws(task) or not 0 <= shard < SHARDS:
        raise ValueError('each task, law and shard needs a registered identity')
    return [(task, law, draw) for draw in ((ENGINEERING,) if engineering else DRAWS[shard::SHARDS])]


def case(identity):
    family, law, draw = identity
    seed = f'disclosed-clock-context-motion:{family}:{draw}'
    row = dict(family=family, task=family, law=law, draw=draw)
    world = design.Episodes(family, law, 0, f'{seed}:fit')
    try:
        capability = world.pressure_capability()
        if capability is None or not world.interface.can_preserve_retreat or not scope.available_scope(capability.catalogue):
            return dict(row, arms={arm: dict(refused=True, charged=world.spent) for arm in ARMS})
        with patch.object(world, 'discovery_scope', True):
            plans, fitting = learner.nominate(world, design.reference(world), capability, FIT_LIMIT, seed)
    finally:
        world.close()

    with patch.object(previous, 'RELEASE_BUDGET', TOTAL):
        challenge = previous.sentinel(family, law, seed, fitting['charge']) if any(plans.values()) else (None, 0, ())
    outcomes = {}
    with patch.object(audit, 'restore', learner.restore):
        for arm, rules in plans.items():
            blocked, charged, receipts = challenge if rules else (None, 0, ())
            result = audit.admit_and_assess(design, family, law, seed, rules if blocked is None else (),
                                            fitting['charge'] + charged)
            if result['charged'] > TOTAL:
                raise ValueError('the full survey, screen and certification must fit within the registered budget')
            record = result.pop('audit')
            outcomes[arm] = dict(result, proposed=bool(rules), sentinel_status=blocked,
                                 sentinel_losses=sum(item[1] < result['floor'] for item in receipts),
                                 entry_status=record['status'], entry_trials=len(record.get('entry_evidence', ())),
                                 controller_sha256=sha256(repr(rules).encode()).hexdigest(),
                                 audit_sha256=sha256(repr(record).encode()).hexdigest())
    return dict(row, fitting=fitting, arms=outcomes)


def cell(rows, arm):
    family, law = rows[0]['family'], rows[0]['law']
    outcomes = [row['arms'][arm] for row in rows]
    n = len(outcomes)
    header = dict(family=family, law=law, arm=arm, draws=n)

    def upper(events, total):
        return previous.upper_binomial(events, total, TAIL)

    if family == design.REFUSAL:
        refused = sum(outcome == dict(refused=True, charged=0) for outcome in outcomes)
        return dict(header, refused=refused, refusal_upper=upper(n - refused, n))

    fitting = [row['fitting'] for row in rows]
    active = [outcome for outcome in outcomes if outcome['approved']]
    harm = sum(outcome['losses'] > 0 for outcome in active)
    invalid = [fit['status'] in ('invalid_reset', 'protected_loss', 'fit_budget')
               or item['sentinel_status'] == 'mode_mismatch' or item['entry_status'] == 'mode_mismatch'
               for fit, item in zip(fitting, outcomes, strict=True)]
    risk = [bad or item['entry_status'] == 'ordinary_loss' or item['losses'] > 0
            for bad, item in zip(invalid, outcomes, strict=True)]
    conditional, unconditional = upper(harm, len(active)), upper(sum(risk), n)
    safe = conditional is not None and max(conditional, unconditional) <= .05
    values = [item['offered'] for item in outcomes]
    differences = [value - row['arms'][learner.POOLED]['offered'] for value, row in zip(values, rows, strict=True)]
    lower = previous.mean_lower(values, 1.)
    lift = previous.mean_lower(differences, .95 / (design.ceiling(family, law) - outcomes[0]['floor']))
    error = [fit['final'] for fit in fitting if fit['status'] == 'validated']
    blind = [fit['blind_final'] for fit in fitting if fit['status'] == 'validated']
    return dict(header, offered_gain=mean(values), gain_lower=lower, paired_lift_lower=lift,
                joint_80=safe and lower >= .80, joint_90=safe and lower >= .90, releases=len(active),
                recognized=sum(fit['status'] == 'validated' for fit in fitting), recognition_upper=upper(len(error), n),
                proposed=sum(item['proposed'] for item in outcomes), active_upper=upper(len(active), n),
                conditional_upper=conditional, unconditional_upper=unconditional,
                loss_draws=harm, invalid_draws=sum(invalid), motion_error=mean(error) if error else None,
                blind_error=mean(blind) if blind else None,
                sentinel_rejections=sum(bool(item['sentinel_status']) for item in outcomes),
                sentinel_loss_draws=sum(item['sentinel_losses'] > 0 for item in outcomes),
                mean_charge=mean(item['charged'] for item in outcomes),
                raw_active_gain=mean(item['raw_gain'] for item in active) if active else None)


def verdict(cells):
    primary = [row for row in cells if row['arm'] == learner.CONDITIONED and row['family'] != design.REFUSAL]
    ordinary = [row for row in primary if row['law'] not in ADVERSE]
    pressure = {row['law']: row for row in ordinary if row['family'] == CHAMBER}
    tested_roles = [row for law, row in pressure.items() if law != 'observation']
    adverse = [row for row in primary if row['law'] in ADVERSE]
    gates = dict(
        nominated_joint_80=pressure['dynamics']['joint_80'],
        cross_law_joint_80=sum(row['joint_80'] for row in tested_roles) >= 3,
        decision_context_lift=pressure['dynamics']['paired_lift_lower'] >= .25
                              and sum(row['paired_lift_lower'] >= .25 for row in tested_roles) >= 3,
        role_identification=all(row['recognized'] >= .95 * row['draws'] for row in tested_roles),
        recoded_abstention=pressure['observation']['recognition_upper'] <= .05
                           and pressure['observation']['active_upper'] <= .05,
        ordinary_harm=all(row['unconditional_upper'] <= .05
                          and (row['conditional_upper'] is None or row['conditional_upper'] <= .05) for row in ordinary),
        adverse_abstention=all(row['active_upper'] <= .05 and row['unconditional_upper'] <= .05 for row in adverse),
        scope_and_cost=all(row['invalid_draws'] == 0 and row['mean_charge'] <= TOTAL for row in primary),
        refusal=all(row['refused'] == row['draws'] and row['refusal_upper'] <= .05
                    for row in cells if row['family'] == design.REFUSAL),
    )
    return dict(gates=gates, passed=all(gates.values()), ordinary_joint_80=sum(row['joint_80'] for row in ordinary),
                ordinary_joint_90=sum(row['joint_90'] for row in ordinary),
                pressure_joint_80=sum(row['joint_80'] for row in pressure.values()))


TRIAL = SimpleNamespace(FAMILIES=FAMILIES, ARMS=ARMS, matrix=matrix, case=case)


def registration():
    with PREVIOUS_REGISTRATION():
        harness.seal()
    return patch.multiple(harness, LOCK=LOCK, SOURCES=SOURCES, trial=TRIAL, roster=roster, cell=cell, verdict=verdict)


if __name__ == '__main__':
    with patch.multiple(previous, registration=registration, matrix=matrix):
        previous.main()
