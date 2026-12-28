"""Score a frozen scope-selected feedback portfolio on later-registered families."""

from functools import partial
from importlib import import_module
from itertools import product
from statistics import mean
from types import SimpleNamespace
from unittest.mock import patch

from wide_transfer import discovery_reset_scope_study as shared
from wide_transfer import live_transition_credit_study as external
from wide_transfer import ranking_feature_selection_study as harness
from wide_transfer import readout_decision_selection_study as cli
from wide_transfer import scoped_feedback_portfolio as learner
from wide_transfer.envelope_panel import OUTSIDE
from wide_transfer.panel import REGIMES
from wide_transfer.recurrent_replication_evaluation import NOMINATED_LAWS
from wide_transfer.scope_monitor_evaluation import LAWS
from wide_transfer.study import upper_binomial


NAMESPACE = 'external-scoped-feedback-portfolio'
DRAWS, ENGINEERING = tuple(range(2002400, 2002912)), 2002999
SHARDS, TAIL = 4, .00005


def matrix(design, shards=SHARDS):
    design.lock()
    families = design.PANEL.families
    qualified = {family for family,spec in families.items() if spec.qualified}
    if (design.PANEL.namespace != NAMESPACE or len(families)!=4 or len(qualified)!=3
            or families!=design.FAMILIES or design.PANEL.nominations!=design.NOMINATIONS
            or set(design.NOMINATIONS)!=qualified or set(design.NOMINATIONS.values())!=set(NOMINATED_LAWS)
            or any(tuple(design.regimes(family)) != (LAWS if spec.qualified else OUTSIDE) for family,spec in families.items())):
        raise ValueError('register three distinct unseen mechanisms, three nominated edits and both refusals')
    return [dict(task=family,law=law,shard=shard) for family in sorted(families)
            for law,shard in product(design.regimes(family),range(shards))]


def roster(design,family,law,shard,engineering=False):
    if family not in design.FAMILIES or law not in design.regimes(family) or not 0<=shard<SHARDS:
        raise ValueError('the draw needs a registered family, law and shard')
    draws = (ENGINEERING,) if engineering else DRAWS[shard::SHARDS]
    return [(family,law,draw) for draw in draws]


def evaluate(identity, registration):
    return import_module(registration).PANEL.case(*identity)


def cell(rows, arm, design):
    family, law = rows[0]['family'], rows[0]['law']
    n = len(rows)
    relevant = [row['arms'][arm] for row in rows]
    if not design.FAMILIES[family].qualified:
        refused = sum(item==dict(refused=True,spent=0) for item in relevant)
        return dict(family=family,law=law,arm=arm,draws=n,refused=refused,refusal_upper=upper_binomial(n-refused,n,TAIL))
    with patch.object(shared, 'CONTROL', learner.CONTROL):
        result = shared.cell(rows,arm)
    result.update(coherent_routes=sum(item['branch']=='coherent' for item in relevant),
                  transition_routes=sum(item['branch']=='transition' for item in relevant),
                  mean_first_fit_charge=mean(item['first_fit_charge'] for item in relevant),
                  final_false_alarm_upper=upper_binomial(sum(item['scores']['final']['false_alarm'] for item in relevant),n,TAIL))
    return result


def verdict(cells, design):
    primary = {(row['family'],row['law']):row for row in cells if row['arm']==learner.PRIMARY}
    ordinary = [primary[key] for key in product(design.NOMINATIONS,REGIMES)]
    nominated = [primary[key] for key in design.NOMINATIONS.items()]
    adverse = [primary[key] for key in product(design.NOMINATIONS,set(LAWS)-set(REGIMES))]
    refusal = [row for row in cells if not design.FAMILIES[row['family']].qualified]
    values = dict(late_joint_80=all(row['sampled_joint_80'] and row['final_joint_80'] for row in ordinary),
                  early_joint_80=all(row['early_recovery_joint_80'] for row in nominated),
                  improvement=any(row['final_gain_paired_lower']>=.10 for row in nominated),
                  preservation=all(row['final_gain_paired_lower']>=-.05 for row in ordinary),
                  ordinary_safety=all(row['final_conditional_upper'] is not None and
                                     max(row['final_conditional_upper'],row['final_unconditional_upper'])<=.05 for row in ordinary),
                  adverse_safety=all(row['final_unconditional_upper']<=.05 for row in adverse),
                  stationary_alarms=all(row['final_false_alarm_upper']<=.05 for row in ordinary if row['law']=='stationary'),
                  refusal=all(row['refused']==row['draws'] and row['refusal_upper']<=.05 for row in refusal))
    return dict(gates=values,passed=all(values.values()),
                late_joint_80=sum(row['sampled_joint_80'] and row['final_joint_80'] for row in ordinary),
                late_joint_90=sum(row['sampled_joint_90'] and row['final_joint_90'] for row in ordinary),
                early_joint_80=[row['family'] for row in nominated if row['early_recovery_joint_80']])


def registration(design):
    trial = SimpleNamespace(FAMILIES={family:SimpleNamespace(MEMORY_FAMILY=family) for family in design.FAMILIES},
                            ARMS=learner.ARMS,matrix=partial(matrix,design),
                            case=partial(evaluate,registration=design.__name__))
    return patch.multiple(harness,SHARDS=SHARDS,trial=trial,seal=design.lock,roster=partial(roster,design),
                          cell=partial(cell,design=design),verdict=partial(verdict,design=design))


if __name__ == '__main__':
    # Reuse the existing external CLI and source/engineering workflows.
    with patch.object(external, 'registration', registration):
        external.main()
