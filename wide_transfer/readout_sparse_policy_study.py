"""Prospectively compare source allocation and binary policy search in disclosed custody."""

from itertools import product
from statistics import mean
from types import SimpleNamespace
from unittest.mock import patch

from wide_transfer import local_effect_composition_study as bounds
from wide_transfer import ranking_feature_selection_study as base
from wide_transfer import readout_decision_selection_study as cli
from wide_transfer import readout_response_window_external_panel as panel
from wide_transfer import readout_sparse_policy_development as learner
from wide_transfer.study import upper_binomial
from wide_transfer.verify import ROOT


ARMS = *learner.ARMS, 'longer_survey_and_search'
LAWS = ('stationary', 'dynamics', 'objective', 'observation', 'actions')
SHARDS, TAIL = 8, .0005
LOCK = ROOT/'wide_transfer/readout-sparse-policy-lock.json'
SOURCES = (
    'WIDE_TRANSFER_READOUT_SPARSE_POLICY_DEVELOPMENT.md',
    '.github/workflows/wide-transfer-readout-sparse-policy.yml',
    'wide_transfer/readout_sparse_policy_development.py',
    'wide_transfer/readout_sparse_policy_study.py',
    'wide_transfer/readout-response-window-external-lock.json',
    'wide_transfer/readout-decision-selection-lock.json',
)


def case(identity):
    task, law, draw = identity
    if task != 'custody':
        raise ValueError('the prospective comparison has a single disclosed mechanism')
    return dict(learner.case((panel.CUSTODY,law,draw),ARMS), task=task)


def matrix(shards):
    return [dict(task='custody',law=law,shard=shard) for law,shard in product(LAWS,range(shards))]


TRIAL = SimpleNamespace(FAMILIES={'custody':SimpleNamespace(MEMORY_FAMILY=panel.CUSTODY)}, ARMS=ARMS, LAWS=LAWS,
                        DRAWS=tuple(range(1976200,1976456)), ENGINEERING=1976999, case=case, matrix=matrix)


def covered(arm):
    return arm['source_status']=='complete' and arm['sources']==2


def cell(rows, arm):
    records = [row['arms'][arm] for row in rows]
    offers = [record['offered'] for record in records]
    active = [record for record in records if record['approved']]
    losses = sum(record['losses']>0 for record in active)
    risky_probes = sum(any(raw<record['floor'] for _,_,raw,_,_ in record['policy_screen']) for record in records)
    risk = upper_binomial(losses,len(active),TAIL) if active else None
    reference = [row['arms']['spread_queries']['offered'] for row in rows]
    short = [row['arms']['spread_and_search'] for row in rows]
    post_caps = [row['arms'][arm]['charged'] for row in rows]
    screen = [len(record['policy_screen']) for record in records]
    return dict(family=rows[0]['family'], task=rows[0]['task'], law=rows[0]['law'], arm=arm, draws=len(rows),
                confirmed_two_sources=sum(map(covered,records)), approved=len(active), harm_upper=risk,
                harm_draws=losses, risky_screen_draws=risky_probes, mean_offer=mean(offers),
                mean_charged=mean(post_caps), mean_screen_resets=mean(screen),
                preselected=sum(any(raw>row['floor'] for _,_,raw,_,_ in row['policy_screen']) for row in records),
                oracle_80=bounds.bounded_lower([gain-.80 for gain in offers])>0,
                oracle_90=bounds.bounded_lower([gain-.90 for gain in offers])>0,
                lift_over_randomized_fit=bounds.bounded_lower([a-b for a,b in zip(offers,reference,strict=True)]),
                source_lift_over_short_survey=bounds.bounded_lower([int(covered(a))-int(covered(b))
                                                                  for a,b in zip(records,short,strict=True)]))


def verdict(cells):
    arm = [row for row in cells if row['arm'] == ARMS[-1]]
    if {row['law'] for row in arm} != set(LAWS):
        raise ValueError('provide every preregistered pure law')
    passes = lambda row: row['harm_upper'] is not None and row['harm_upper']<=.05
    joint80 = sum(row['oracle_80'] and passes(row) for row in arm)
    joint90 = sum(row['oracle_90'] and passes(row) for row in arm)
    gates = dict(gain_and_harm=joint80==len(LAWS),
                 lift_over_randomized_fit=all(row['lift_over_randomized_fit']>=.20 for row in arm),
                 added_source_evidence=all(row['source_lift_over_short_survey']>=.05 for row in arm),
                 safe_screen=all(row['risky_screen_draws']==0 for row in arm))
    return dict(gates=gates, passed=all(gates.values()), joint_80=joint80, joint_90=joint90)


def registration():
    return patch.multiple(base, SHARDS=SHARDS, LOCK=LOCK, SOURCES=SOURCES, trial=TRIAL, cell=cell, verdict=verdict)


if __name__ == '__main__':
    with patch.object(cli, 'registration', registration):
        cli.main()
