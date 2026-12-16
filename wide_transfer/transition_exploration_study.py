"""Preregister an intervention scheduling comparison for raw fitting risk."""

from itertools import product
from statistics import mean
from types import SimpleNamespace
from unittest.mock import patch

from wide_transfer import live_readout_commitment_external_panel as panel
from wide_transfer import nonrepeating_transition_credit as guarded
from wide_transfer import protected_transition_credit as credit
from wide_transfer import ranking_feature_selection_study as harness
from wide_transfer import readout_decision_selection as admission
from wide_transfer import readout_decision_selection_study as cli
from wide_transfer import transition_credit_study as prior
from wide_transfer.local_effect_composition_study import bounded_lower
from wide_transfer.panel import REGIMES
from wide_transfer.recurrent_option_online import FIT_CHARGE
from wide_transfer.study import upper_binomial
from wide_transfer.verify import ROOT


UNIFORM, NONREPEATING = 'uniform', 'nonrepeating'
ARMS = UNIFORM, NONREPEATING
FAMILIES = (*prior.CORE, prior.REFUSAL)
DRAWS, ENGINEERING = tuple(range(1987100, 1987612)), 1987999
SHARDS, TAIL = 4, .0005
LOCK = ROOT/'wide_transfer/transition-exploration-lock.json'
SOURCES = ('WIDE_TRANSFER_TRANSITION_EXPLORATION.md', '.github/workflows/wide-transfer-transition-exploration.yml',
           'wide_transfer/transition_exploration_study.py', 'wide_transfer/nonrepeating_transition_credit.py',
           'wide_transfer/tests/test_nonrepeating_transition_credit.py', 'wide_transfer/transition-credit-lock.json',
           'wide_transfer/live-readout-commitment-external-lock.json')


def laws(family):
    return prior.laws(family)


def matrix(shards):
    return [dict(task=family, law=law, shard=shard) for family in FAMILIES
            for law, shard in product(laws(family), range(shards))]


def roster(family, law, shard, engineering=False):
    if family not in FAMILIES or law not in laws(family) or not 0 <= shard < SHARDS:
        raise ValueError('use the registered family, law and shard')
    draws = (ENGINEERING,) if engineering else DRAWS[shard::SHARDS]
    return [(family, law, draw) for draw in draws]


def case(identity):
    family, law, draw = identity
    seed = f'disclosed-transition-exploration:{family}:{draw}'
    arms = {}
    for arm, method in ((UNIFORM, credit), (NONREPEATING, guarded)):
        world = panel.Episodes(family, law, 0, f'{seed}:fit')
        try:
            if world.pressure_capability() is None or not world.interface.can_preserve_retreat:
                arms[arm] = dict(refused=True, charged=world.spent)
                continue
            experience, fit = method.collect(world, panel.reference(world), seed, world.baseline, lambda _: world.raw,
                                             FIT_CHARGE)
            policies, boundaries = method.fit(experience)
            charge = world.spent
        finally:
            world.close()

        with patch.object(admission, 'restore', credit.restore):
            result = admission.admit_and_assess(panel, family, law, seed, policies[credit.LOCALIZED], charge)
        supported = int((credit.counts(experience).sum(axis=2) >= credit.MIN_PAIR).sum()) if experience is not None else 0
        repeated = int((experience.actions[:, 1:] == experience.actions[:, :-1]).sum()) if experience is not None else None
        arms[arm] = dict(result, fit=fit, boundaries=boundaries, supported=supported, repeated=repeated)
    return dict(task=family, family=family, law=law, draw=draw, arms=arms)


TRIAL = SimpleNamespace(FAMILIES={family: SimpleNamespace(MEMORY_FAMILY=family) for family in FAMILIES},
                        ARMS=ARMS, case=case, matrix=matrix)


def cell(rows, arm):
    family, law = rows[0]['family'], rows[0]['law']
    records = [row['arms'][arm] for row in rows]
    total = len(records)
    summary = dict(family=family, law=law, arm=arm, draws=total)
    if family == prior.REFUSAL:
        refused = sum(record == dict(refused=True, charged=0) for record in records)
        return dict(summary, refused=refused, refusal_upper=upper_binomial(total-refused, total, TAIL))

    active = [record for record in records if record['approved']]
    gains = [record['offered'] for record in records]
    dropped = [any(raw < record['floor'] or not valid for raw, _, valid in record['fit']['receipts'])
               for record in records]
    harmed = sum(record['losses'] > 0 for record in active)
    union = sum(loss or record['losses'] > 0 for loss, record in zip(dropped, records, strict=True))
    conditional = upper_binomial(harmed, len(active), TAIL) if active else None
    unconditional = upper_binomial(union, total, TAIL)
    bound = bounded_lower(gains)
    result = dict(summary, approved=len(active), mean_gain=mean(gains), gain_lower=bound,
                  harmful_assessment_draws=harmed, conditional_upper=conditional, unconditional_upper=unconditional,
                  raw_fit_loss_draws=sum(dropped), raw_fit_loss_upper=upper_binomial(sum(dropped), total, TAIL),
                  exposure_pair_coverage=mean(record['supported'] for record in records),
                  detected_cadence=sum(bool(record['boundaries']) for record in records),
                  assignment_violations=sum((record['repeated'] or 0)>0 or record['fit']['status']=='assignment_mismatch'
                                            for record in records),
                  fit_receipts=sum(len(record['fit']['receipts']) for record in records),
                  pressure_rejections=sum(record['audit']['status']=='probe_loss' for record in records),
                  mean_charge=mean(record['charged'] for record in records),
                  paired_lift=bounded_lower([gain-row['arms'][UNIFORM]['offered']
                                             for gain,row in zip(gains,rows,strict=True)]))
    return dict(result, **{f'joint_{target}': conditional is not None and
                          max(conditional, unconditional) <= .05 and bound >= target/100 for target in (80, 90)})


def verdict(cells):
    indexed = {(row['family'], row['law']): row for row in cells if row['arm']==NONREPEATING}
    if set(indexed) != {(family,law) for family in FAMILIES for law in laws(family)}:
        raise ValueError('every registered exploration condition needs a report')
    ordinary = [indexed[key] for key in product(prior.CORE, REGIMES)]
    adverse = [indexed[key] for key in product(prior.CORE, prior.ADVERSE)]
    controls = [row for row in cells if row['family']==prior.REFUSAL]
    gates = dict(adverse_safety=all(row['unconditional_upper'] <= .05 for row in adverse),
                 ordinary_safety=all(row['conditional_upper'] is not None and row['conditional_upper'] <= .05
                                     and row['unconditional_upper'] <= .05 for row in ordinary),
                 ordinary_preservation=all(row['paired_lift'] >= -.05 for row in ordinary),
                 no_consecutive_assignments=all(row['assignment_violations'] == 0 for row in (*ordinary,*adverse)),
                 refusal=all(row['refused']==row['draws'] and row['refusal_upper']<=.05 for row in controls))
    return dict(passed=all(gates.values()), gates=gates,
                joint_80=[(row['family'], row['law']) for row in ordinary if row['joint_80']],
                joint_90=[(row['family'], row['law']) for row in ordinary if row['joint_90']])


def registration():
    return patch.multiple(harness, SHARDS=SHARDS, LOCK=LOCK, SOURCES=SOURCES, trial=TRIAL,
                          cell=cell, verdict=verdict, roster=roster)


if __name__ == '__main__':
    with patch.object(cli, 'registration', registration):
        cli.main()
