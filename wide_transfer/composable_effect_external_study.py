"""Test portable composition under independently chosen environments and edits."""

from importlib import import_module
from itertools import product
from unittest.mock import patch

from wide_transfer import composable_effect_portfolio as portfolio
from wide_transfer import observed_effect_external_study as preceding
from wide_transfer import persistent_event_external_study as runner
from wide_transfer import recurrent_context_transfer_study as reports
from wide_transfer.panel import REGIMES


NAMESPACE = 'external-composable-effect-portfolio'
DRAWS, ENGINEERING = tuple(range(1967200, 1968224)), 1968999
QUALIFICATION_SHARDS, REFUSAL_SHARDS = 64, 8
ARMS, PHASES = portfolio.ARMS, portfolio.PHASES


def matrix(design):
    with patch.multiple(preceding, NAMESPACE=NAMESPACE, DRAWS=DRAWS, ENGINEERING=ENGINEERING):
        jobs = preceding.matrix(design)
    types = (design.NOMINATIONS.get(design.SPATIAL_FAMILY), design.NOMINATIONS.get(design.MEMORY_FAMILY),
             design.NOMINATIONS.get(design.NUMERICAL_FAMILY))
    if types != ('actions', 'objective', 'dynamics'):
        raise ValueError('require one distinct nominated change for each learned effect type')
    return jobs


def evaluate(identity, registration):
    panel = import_module(registration).PANEL
    row = panel.case(*identity)
    portfolio.validate(panel, row, identity)
    return row


def verdict(cells, design):
    indexed = {(row['family'],row['regime'],row['phase']): row for row in cells
               if row['qualified'] and row['arm'] == portfolio.PRIMARY}
    late = [indexed[key] for key in product(design.NOMINATIONS, REGIMES, PHASES[:2])]
    early = [indexed[family, law, PHASES[-1]] for family,law in design.NOMINATIONS.items()]
    early_pass = [(row['family'],row['regime']) for row in early if row['oracle_80'] and row['risk_pass']]
    adverse = [row for (_,law,phase),row in indexed.items() if law not in REGIMES and phase in PHASES[:2]]
    controls = [row for row in cells if not row['qualified']]
    scope_lift = all(indexed[family, 'stationary', phase]['portfolio_lift_lower'] >= .10
                     and indexed[family, 'stationary', phase][scope] > 0
                     and indexed[family, 'stationary', phase]['risk_pass']
                     for family, scope in ((design.SPATIAL_FAMILY, 'local_operation_active'),
                                           (design.MEMORY_FAMILY, 'compact_source_active'))
                     for phase in PHASES[:2])
    gates = dict(late_gain_and_harm=all(row['oracle_80'] and row['risk_pass'] for row in late),
                 early_recovery=len(early_pass) >= 2,
                 preservation=all(row['portfolio_lift_lower'] >= -.05 for row in late),
                 scope_lift=scope_lift,
                 stationary_alarms=all(row['false_alarm_upper'] <= .05 for row in late if row['regime'] == 'stationary'),
                 adverse_safety=all(row['unconditional_pass'] for row in adverse),
                 refusal=all(row['control_pass'] for row in controls))
    return dict(gates=gates, passed=all(gates.values()), early_joint_80=early_pass,
                late_joint_80=sum(row['oracle_80'] and row['risk_pass'] for row in late),
                late_joint_90=sum(row['oracle_90'] and row['risk_pass'] for row in late))


def assemble(design, source, output):
    def qualify(cells, _):
        return verdict(cells, design)

    with patch.multiple(reports, DRAWS=DRAWS, ARMS=ARMS, matrix=matrix, verdict=qualify):
        reports.assemble(design, source, output)


if __name__ == '__main__':
    with patch.multiple(runner, matrix=matrix, evaluate=evaluate, assemble=assemble):
        runner.main()
