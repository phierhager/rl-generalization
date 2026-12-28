"""Preregister coverage-matched forecasts and complete commitment policy trials."""

from itertools import product
from statistics import mean
from types import SimpleNamespace
from unittest.mock import patch

from wide_transfer import local_effect_composition_study as bounds
from wide_transfer import ranking_feature_selection_study as base
from wide_transfer import readout_commitment_search as learner
from wide_transfer import readout_commitment_search_development as trial
from wide_transfer import readout_decision_selection_study as cli
from wide_transfer.study import upper_binomial
from wide_transfer.verify import ROOT


ARMS, LAWS = learner.ARMS, trial.LAWS
SHARDS, TAIL = 8, .0005
LOCK = ROOT/'wide_transfer/readout-commitment-search-lock.json'
SOURCES = (
    'WIDE_TRANSFER_READOUT_COMMITMENT_SEARCH_DEVELOPMENT.md',
    '.github/workflows/wide-transfer-readout-commitment-search.yml',
    'wide_transfer/readout_commitment_search.py',
    'wide_transfer/readout_commitment_search_development.py',
    'wide_transfer/readout_commitment_search_study.py',
    'wide_transfer/readout-response-window-external-lock.json',
    'wide_transfer/readout-sparse-policy-lock.json',
)


def matrix(shards):
    return [dict(task=task,law=law,shard=shard) for task,law,shard in product(trial.FAMILIES,LAWS,range(shards))]


TRIAL = SimpleNamespace(FAMILIES={task:SimpleNamespace(MEMORY_FAMILY=family)
                                  for task,family in trial.FAMILIES.items()}, ARMS=ARMS, LAWS=LAWS,
                        DRAWS=tuple(range(1977300,1977556)), ENGINEERING=1977999, case=trial.case, matrix=matrix)


def cell(rows, arm):
    outcomes = [row['arms'][arm] for row in rows]
    reference = [row['arms'][ARMS[0]] for row in rows]
    restricted = [row['arms']['restricted_commands'] for row in rows]
    active = [record for record in outcomes if record['approved']]
    harmed = sum(record['losses']>0 for record in active)
    offers = [record['offered'] for record in outcomes]
    return dict(family=rows[0]['family'], task=rows[0]['task'], law=rows[0]['law'], arm=arm, draws=len(rows),
                supported=sum(record['candidates']>0 for record in outcomes), approved=len(active),
                harm_draws=harmed, harm_upper=upper_binomial(harmed,len(active),TAIL) if active else None,
                unsafe_fit=sum(record['unsafe_fit'] for record in outcomes),
                same_fit_as_unconstrained=sum(a['evidence_sha256']==b['evidence_sha256']
                                             for a,b in zip(outcomes,reference,strict=True)),
                matched_fallback=sum(a==b for a,b in zip(outcomes,reference,strict=True) if not a['candidates']),
                mean_charged=mean(record['charged'] for record in outcomes), mean_offer=mean(offers),
                oracle_80=bounds.bounded_lower([gain-.80 for gain in offers])>0,
                oracle_90=bounds.bounded_lower([gain-.90 for gain in offers])>0,
                lift_over_unconstrained=bounds.bounded_lower([a-b['offered'] for a,b in zip(offers,reference,strict=True)]),
                lift_over_restricted=bounds.bounded_lower([a-b['offered'] for a,b in zip(offers,restricted,strict=True)]))


def verdict(cells):
    escrow = [row for row in cells if row['task']=='escrow']
    complete = [row for row in escrow if row['arm']=='complete_policies']
    same_data = [row for row in escrow if row['arm']=='all_commands']
    thermal = [row for row in cells if row['task']=='thermal' and row['arm']=='complete_policies']
    if any({row['law'] for row in group}!=set(LAWS) for group in (complete,same_data,thermal)):
        raise ValueError('all five registered laws must be available')

    def joint(row, target):
        return row[f'oracle_{target}'] and row['harm_upper'] is not None and row['harm_upper']<=.05

    gates = dict(joint_target=all(joint(row,80) for row in complete),
                 structured_forecast_lift=all(row['lift_over_unconstrained']>=.15 for row in same_data),
                 matched_forecast_data=all(row['same_fit_as_unconstrained']==row['draws'] for row in same_data),
                 safe_fit=all(row['unsafe_fit']==0 for row in (*complete,*thermal)),
                 thermal_preservation=all(row['lift_over_unconstrained']>=-.05 for row in thermal),
                 identical_unsupported_fallback=all(row['matched_fallback']==row['draws']-row['supported']
                                                    for row in cells))
    return dict(passed=all(gates.values()), gates=gates,
                screen_advantage=all(row['lift_over_restricted']>=.05 for row in complete),
                joint_80=sum(joint(row,80) for row in complete),
                joint_90=sum(joint(row,90) for row in complete))


def registration():
    return patch.multiple(base, SHARDS=SHARDS, LOCK=LOCK, SOURCES=SOURCES, trial=TRIAL, cell=cell, verdict=verdict)


if __name__ == '__main__':
    with patch.object(cli, 'registration', registration):
        cli.main()
