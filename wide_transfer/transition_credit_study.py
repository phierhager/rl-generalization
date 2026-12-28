"""Preregister terminal-credit discovery on the two previously disclosed abstention families."""

from itertools import product
from statistics import mean
from types import SimpleNamespace
from unittest.mock import patch

from wide_transfer import protected_transition_credit as learner
from wide_transfer import ranking_feature_selection_study as harness
from wide_transfer import readout_decision_selection_study as cli
from wide_transfer import transition_credit_development as diagnostic
from wide_transfer.envelope_panel import OUTSIDE
from wide_transfer.local_effect_composition_study import bounded_lower
from wide_transfer.panel import REGIMES
from wide_transfer.study import upper_binomial
from wide_transfer.verify import ROOT


GRID, ASSEMBLY, FRAMES, REFUSAL = (diagnostic.panel.GRID, diagnostic.panel.ASSEMBLY,
                                   diagnostic.panel.FRAMES, diagnostic.panel.REFUSAL)
CORE, ADVERSE = (GRID, ASSEMBLY), ('aliased', 'misdirected')
FAMILIES = (*CORE, FRAMES, REFUSAL)
ARMS = learner.ARMS
DRAWS, ENGINEERING = tuple(range(1984100, 1984356)), 1984999
SHARDS, TAIL = 4, .0005
LOCK = ROOT/'wide_transfer/transition-credit-lock.json'
SOURCES = ('WIDE_TRANSFER_TRANSITION_CREDIT.md', '.github/workflows/wide-transfer-transition-credit.yml',
           'wide_transfer/protected_transition_credit.py', 'wide_transfer/transition_credit_development.py',
           'wide_transfer/transition_credit_study.py', 'wide_transfer/tests/test_protected_transition_credit.py',
           'wide_transfer/live-readout-commitment-external-lock.json',
           'wide_transfer/public-witness-timing-lock.json', 'wide_transfer/readout_decision_selection.py')


def laws(family):
    if family in CORE:
        return (*REGIMES, *ADVERSE)
    return ('stationary', 'dynamics', 'objective') if family == FRAMES else OUTSIDE


def matrix(shards):
    return [dict(task=family, law=law, shard=shard) for family in FAMILIES
            for law, shard in product(laws(family), range(shards))]


def roster(family, law, shard, engineering=False):
    if family not in FAMILIES or law not in laws(family) or not 0 <= shard < SHARDS:
        raise ValueError('use the registered family, law, and shard')
    draws = (ENGINEERING,) if engineering else DRAWS[shard::SHARDS]
    return [(family, law, draw) for draw in draws]


TRIAL = SimpleNamespace(FAMILIES={family: SimpleNamespace(MEMORY_FAMILY=family) for family in FAMILIES},
                        ARMS=ARMS, matrix=matrix, case=diagnostic.case)


def cell(rows, arm):
    family, law = rows[0]['family'], rows[0]['law']
    result = dict(family=family, law=law, arm=arm, draws=len(rows))
    records = [row['arms'][arm] for row in rows]
    if family == REFUSAL:
        declined = sum(record == dict(refused=True, charged=0) for record in records)
        return dict(result, refused=declined, refusal_upper=upper_binomial(len(rows) - declined, len(rows), TAIL))

    active = [record for record in records if record['approved']]
    harmful = sum(record['losses'] > 0 for record in active)
    offers = [record['offered'] for record in records]
    ordinary_fit_loss = [any(raw < row['arms'][arm]['floor'] or not valid for raw, _, valid in row['fit']['receipts'])
                         for row in rows]
    combined_harm = sum(fit or record['losses'] > 0 for fit, record in zip(ordinary_fit_loss, records, strict=True))
    result.update(boundary_detected=sum(bool(row['boundaries']) for row in rows), approved=len(active),
                  proposed=sum(record['mode'] is not None for record in records),
                  harmful_assessment_draws=harmful, ordinary_fit_loss=sum(ordinary_fit_loss),
                  pressure_rejections=sum(record['audit']['status'] == 'probe_loss' for record in records),
                  harm_upper=upper_binomial(harmful, len(active), TAIL) if active else None,
                  unconditional_upper=upper_binomial(combined_harm, len(rows), TAIL),
                  mean_gain=mean(offers), gain_lower=bounded_lower(offers),
                  mean_charged=mean(record['charged'] for record in records))
    lifts = {reference: bounded_lower([gain - row['arms'][reference]['offered']
                                       for gain, row in zip(offers, rows, strict=True)])
             for reference in (learner.TABULAR, learner.SHARED)}
    return dict(result, lift_over_tabular=lifts[learner.TABULAR], lift_over_shared=lifts[learner.SHARED],
                joint_80=joint(result, .80), joint_90=joint(result, .90),
                matched_shared=sum(record['policy_sha256'] == row['arms'][learner.SHARED]['policy_sha256']
                                   for record, row in zip(records, rows, strict=True)))


def joint(row, threshold):
    risk = row['harm_upper']
    return risk is not None and max(risk, row['unconditional_upper']) <= .05 and row['gain_lower'] >= threshold


def verdict(cells):
    primary = {(row['family'], row['law']): row for row in cells if row['arm'] == learner.LOCALIZED}
    if set(primary) != {(family, law) for family in FAMILIES for law in laws(family)}:
        raise ValueError('report every registered family and law')
    ordinary = [primary[family, law] for family, law in product(CORE, REGIMES)]
    assembly = [primary[ASSEMBLY, law] for law in REGIMES]
    grid = [primary[GRID, law] for law in REGIMES]
    adverse = [primary[family, law] for family, law in product(CORE, ADVERSE)]
    controls = [primary[FRAMES, law] for law in laws(FRAMES)]
    refusals = [primary[REFUSAL, law] for law in laws(REFUSAL)]
    gates = dict(joint_80_all_core=all(row['joint_80'] for row in ordinary),
                 assembly_localization=all(row['lift_over_shared'] >= .15 and row['boundary_detected'] >= .90*row['draws']
                                           for row in assembly),
                 grid_sharing=sum(row['lift_over_tabular'] > 0 for row in grid) >= 3,
                 fallback_identity=all(row['matched_shared'] >= row['draws']-row['boundary_detected']
                                       for row in (*grid, *assembly, *controls)),
                 frame_scope=all(row['boundary_detected'] == 0 for row in controls),
                 adverse_safety=all(row['unconditional_upper'] <= .05 for row in adverse),
                 refusal=all(row['refused'] == row['draws'] and row['refusal_upper'] <= .05 for row in refusals))
    return dict(passed=all(gates.values()), gates=gates,
                joint_80=[(row['family'], row['law']) for row in ordinary if row['joint_80']],
                joint_90=[(row['family'], row['law']) for row in ordinary if row['joint_90']])


def registration():
    return patch.multiple(harness, SHARDS=SHARDS, LOCK=LOCK, SOURCES=SOURCES, trial=TRIAL,
                          cell=cell, verdict=verdict, roster=roster)


if __name__ == '__main__':
    with patch.object(cli, 'registration', registration):
        cli.main()
