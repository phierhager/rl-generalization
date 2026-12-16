"""Assess independently registered environments after sealing the reply-window learner."""

from importlib import import_module
from itertools import product
from unittest.mock import patch

from wide_transfer import composable_effect_portfolio as portfolio
from wide_transfer import live_readout_timing_development as timing
from wide_transfer import persistent_event_external_study as runner
from wide_transfer import readout_response_window as learner
from wide_transfer import recurrent_context_transfer_study as reports
from wide_transfer.envelope_panel import OUTSIDE
from wide_transfer.monitored_composition_evaluation import live_at
from wide_transfer.panel import REGIMES
from wide_transfer.readout_timing_repair import LAGS
from wide_transfer.scope_monitor_evaluation import LAWS


NAMESPACE = 'external-checked-response-window'
DRAWS, ENGINEERING = tuple(range(1974000, 1974512)), 1974999
QUALIFICATION_SHARDS, REFUSAL_SHARDS = 32, 4
ARMS, PHASES = learner.ARMS, portfolio.PHASES


def comparison():
    return patch.multiple(portfolio, ARMS=ARMS, MARKERS=dict.fromkeys(ARMS), CONTROL=learner.EXACT,
                          PRIMARY=learner.WINDOW, run=learner.run, control=learner.control)


def scope(record, clock, switch):
    current = live_at(record['timeline'], clock)
    preceding = live_at(record['timeline'], switch-1)
    plans = current[1] if current else ()
    compact = bool(plans and plans[0][0][0] == portfolio.compact.TAG)
    window = compact and all(tuple(code[2]) == LAGS for code in plans[0][0][2])
    interrupted = any(switch <= event['time'] <= clock for event in record['alarms'])
    retained = compact and current == preceding and not interrupted
    return dict(window_active=window, retained_scope=retained, window_retained=retained and window)


class Evaluation(portfolio.Evaluation):
    def case(self, family, law, draw):
        identity = family, law, draw
        with comparison():
            row = super().case(*identity)
            portfolio.validate(self, row, identity)
        if not self.families[family].qualified:
            return row
        family_seed = f'{self.namespace}:{family}:{draw}'
        cap = self.families[family].horizon + 1
        floor = self.enforced_floor(family, law)
        for record in row['arms'].values():
            for index, attempt in enumerate(record['receipt']['attempts']):
                timing.verify_attempt(attempt, cap, floor, f'{family_seed}:{index}')
            for phase, clock in zip(PHASES, (*row['clocks'], row['early_clock']), strict=True):
                record['scores'][phase].update(scope(record, clock, row['switch']))
        return row

    def aggregate(self, family, law, rows):
        with comparison():
            cells = super().aggregate(family, law, rows)
        if self.families[family].qualified:
            for cell in cells:
                scores = [row['arms'][cell['arm']]['scores'][cell['phase']] for row in rows]
                for key in ('window_active', 'retained_scope', 'window_retained'):
                    cell[key] = sum(score[key] for score in scores)
        return cells


def matrix(design):
    design.lock()
    families = design.PANEL.families
    qualified = {family for family, spec in families.items() if spec.qualified}
    roster = {family: QUALIFICATION_SHARDS if spec.qualified else REFUSAL_SHARDS for family, spec in families.items()}
    if (design.PANEL.namespace != NAMESPACE or families != design.FAMILIES or len(families) != 4
            or len(qualified) != 3 or design.PANEL.controls != len(OUTSIDE)
            or design.DRAWS != DRAWS or design.ENGINEERING != ENGINEERING or design.SHARDS != roster
            or design.NOMINATIONS != dict.fromkeys(qualified, 'dynamics')
            or design.PANEL.nominations != design.NOMINATIONS
            or any(tuple(design.regimes(family)) != (LAWS if spec.qualified else OUTSIDE)
                   for family, spec in families.items())):
        raise ValueError('require three sealed timing-edit families, complete ordinary and adverse laws, and both refusals')
    jobs = [dict(family=family, shard=shard) for family, count in roster.items() for shard in range(count)]
    return dict(include=sorted(jobs, key=lambda job: (job['shard'], job['family'])))


def evaluate(identity, registration):
    return import_module(registration).PANEL.case(*identity)


def verdict(cells, design):
    qualified = [row for row in cells if row['qualified'] and row['arm'] == learner.WINDOW]
    indexed = {(row['family'], row['regime'], row['phase']): row for row in qualified}
    if set(indexed) != set(product(design.NOMINATIONS, LAWS, PHASES)):
        raise ValueError('every frozen family and law must report all three assessment clocks')
    late = [indexed[key] for key in product(design.NOMINATIONS, REGIMES, PHASES[:2])]
    timing = [indexed[family, law, PHASES[-1]] for family, law in design.NOMINATIONS.items()]
    adverse = [row for row in qualified if row['regime'] not in REGIMES]
    controls = [row for row in cells if not row['qualified']]
    gates = dict(late_gain_and_harm=all(row['oracle_80'] and row['risk_pass'] for row in late),
                 early_timing_gain_and_harm=all(row['oracle_80'] and row['risk_pass'] for row in timing),
                 early_timing_lift=all(row['portfolio_lift_lower'] >= .15 for row in timing),
                 early_retention=all(row['window_retained'] >= .80*row['draws'] for row in timing),
                 stationary_and_other_edit_preservation=all(row['portfolio_lift_lower'] >= -.05
                                                           for row in late if row['regime'] != 'dynamics'),
                 stationary_alarms=all(row['false_alarm_upper'] <= .05 for row in late
                                       if row['regime'] == 'stationary'),
                 adverse_safety=all(row['unconditional_pass'] for row in adverse),
                 refusal=len(controls) == len(OUTSIDE) and all(row['control_pass'] for row in controls))
    return dict(gates=gates, passed=all(gates.values()),
                early_joint_80=[row['family'] for row in timing if row['oracle_80'] and row['risk_pass']],
                early_joint_90=[row['family'] for row in timing if row['oracle_90'] and row['risk_pass']],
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
