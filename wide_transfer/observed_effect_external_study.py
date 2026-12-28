"""Test a sealed observed-effect portfolio on independently selected families."""

from importlib import import_module
from itertools import product
from unittest.mock import patch

from wide_transfer import observed_effect_portfolio as portfolio
from wide_transfer import persistent_event_external_study as runner
from wide_transfer import recurrent_context_transfer_study as reports
from wide_transfer.envelope_panel import OUTSIDE
from wide_transfer.panel import REGIMES
from wide_transfer.recurrent_replication_evaluation import NOMINATED_LAWS
from wide_transfer.scope_monitor_evaluation import LAWS


NAMESPACE = 'external-observed-effect-portfolio'
DRAWS, ENGINEERING = tuple(range(1962000, 1963024)), 1963999
QUALIFICATION_SHARDS, REFUSAL_SHARDS = 64, 8
ARMS, PHASES = portfolio.ARMS, portfolio.PHASES


def matrix(design):
    design.lock()
    families = design.PANEL.families
    qualifying = {family for family, spec in families.items() if spec.qualified}
    expected = {family: QUALIFICATION_SHARDS if spec.qualified else REFUSAL_SHARDS for family, spec in families.items()}
    if (design.PANEL.namespace != NAMESPACE or design.FAMILIES != families or design.DRAWS != DRAWS
            or design.ENGINEERING != ENGINEERING or design.SHARDS != expected or len(families) != 4 or len(qualifying) != 3
            or design.PANEL.controls != len(OUTSIDE) or design.PANEL.nominations != design.NOMINATIONS
            or set(design.NOMINATIONS) != qualifying or sorted(design.NOMINATIONS.values()) != sorted(NOMINATED_LAWS)
            or design.NOMINATIONS.get(design.NUMERICAL_FAMILY) != 'dynamics'
            or any(tuple(design.regimes(family)) != (LAWS if spec.qualified else OUTSIDE) for family, spec in families.items())):
        raise ValueError('the external portfolio needs the frozen roster, distinct edits, and both refusal conditions')
    jobs = [dict(family=family, shard=shard) for family, count in expected.items() for shard in range(count)]
    return dict(include=sorted(jobs, key=lambda row: (row['shard'], row['family'])))


def evaluate(identity, registration):
    panel = import_module(registration).PANEL
    row = panel.case(*identity)
    portfolio.validate(panel, row, identity)
    return row


def verdict(cells, design):
    indexed = {(cell['family'], cell['regime'], cell['phase']):cell for cell in cells
               if cell['qualified'] and cell['arm'] == portfolio.PRIMARY}
    if set(indexed) != set(product(design.NOMINATIONS, LAWS, PHASES)):
        raise ValueError('the primary arm must finish every qualifying checkpoint')
    late = [indexed[key] for key in product(design.NOMINATIONS, REGIMES, PHASES[:2])]
    early = [indexed[family, law, PHASES[-1]] for family, law in design.NOMINATIONS.items()]
    stationary_numerical = [indexed[design.NUMERICAL_FAMILY, 'stationary', phase] for phase in PHASES[:2]]
    adverse = [cell for (_, law, phase), cell in indexed.items() if law not in REGIMES and phase in PHASES[:2]]
    controls = [cell for cell in cells if not cell['qualified']]
    early_pass = [(cell['family'], cell['regime']) for cell in early if cell['oracle_80'] and cell['risk_pass']]
    gates = dict(late_gain_and_harm=all(cell['oracle_80'] and cell['risk_pass'] for cell in late),
                 early_recovery=len(early_pass) >= 2,
                 preservation=all(cell['portfolio_lift_lower'] >= -.05 for cell in late),
                 numerical_lift=all(cell['portfolio_lift_lower'] >= .10 and cell['numerical_active'] > 0
                                    and cell['risk_pass'] for cell in stationary_numerical),
                 stationary_alarms=all(cell['false_alarm_upper'] <= .05 for cell in late if cell['regime'] == 'stationary'),
                 adverse_safety=all(cell['unconditional_pass'] for cell in adverse),
                 refusal=all(cell['control_pass'] for cell in controls))
    return dict(gates=gates, passed=all(gates.values()), early_joint_80=early_pass,
                late_joint_80=sum(cell['oracle_80'] and cell['risk_pass'] for cell in late),
                late_joint_90=sum(cell['oracle_90'] and cell['risk_pass'] for cell in late))


def assemble(design, source, output):
    def qualify(cells, _):
        return verdict(cells, design)

    with patch.multiple(reports, DRAWS=DRAWS, ARMS=ARMS, matrix=matrix, verdict=qualify):
        reports.assemble(design, source, output)


if __name__ == '__main__':
    with patch.multiple(runner, matrix=matrix, evaluate=evaluate, assemble=assemble):
        runner.main()
