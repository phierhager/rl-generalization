"""Qualify a frozen commitment bank on independently registered service tasks."""

from functools import partial
from importlib import import_module
from itertools import product
from unittest.mock import patch

from wide_transfer import live_readout_commitments as learner
from wide_transfer import persistent_event_external_study as runner
from wide_transfer import readout_response_window_study as window
from wide_transfer import recurrent_screen_study as reports
from wide_transfer.envelope_panel import OUTSIDE
from wide_transfer.panel import REGIMES
from wide_transfer.recurrent_replication_evaluation import NOMINATED_LAWS
from wide_transfer.scope_monitor_evaluation import LAWS


NAMESPACE = 'external-readout-commitment-bank'
DRAWS, ENGINEERING = tuple(range(1979000, 1979512)), 1979999
QUALIFICATION_SHARDS, REFUSAL_SHARDS = 32, 4
ARMS, PHASES = learner.ARMS, window.PHASES


def comparison():
    return patch.multiple(window.portfolio, ARMS=ARMS, MARKERS=dict.fromkeys(ARMS),
                          CONTROL=learner.CONTROL, PRIMARY=learner.PRIMARY, run=learner.run,
                          control=learner.control)


class Evaluation(window.Evaluation):
    def case(self, family, law, draw):
        with patch.object(window, 'comparison', comparison):
            row = super().case(family, law, draw)
        if self.families[family].qualified:
            for ledger in row['arms'].values():
                attempts = ledger['receipt']['attempts']
                clocks = (*row['clocks'], row['early_clock'])
                for phase, clock in zip(PHASES, clocks, strict=True):
                    finished = [attempt for attempt in attempts if attempt['finish'] <= clock]
                    bank = [attempt for attempt in finished if attempt['fitted'].get('compact', {}).get('candidates')]
                    ledger['scores'][phase].update(bank_identified=bool(bank),
                                                   bank_approved=any(attempt['approved'] for attempt in bank),
                                                   recertified=any(attempt['approved'] and attempt['start']>=row['switch']
                                                                   for attempt in finished),
                                                   withdrawals=sum(alarm['time']<=clock for alarm in ledger['alarms']))
        return row

    def aggregate(self, family, law, rows):
        with patch.object(window, 'comparison', comparison):
            cells = super().aggregate(family, law, rows)
        if self.families[family].qualified:
            for cell in cells:
                scores = [row['arms'][cell['arm']]['scores'][cell['phase']] for row in rows]
                for key in ('bank_identified','bank_approved','recertified','withdrawals'):
                    cell[key] = sum(score[key] for score in scores)
        return cells


def matrix(design):
    design.lock()
    families = design.PANEL.families
    qualified = {family for family, spec in families.items() if spec.qualified}
    partitions = {family: QUALIFICATION_SHARDS if spec.qualified else REFUSAL_SHARDS
                  for family, spec in families.items()}
    if (design.PANEL.namespace != NAMESPACE or families != design.FAMILIES or len(families) != 4
            or len(qualified) != 3 or design.PANEL.controls != len(OUTSIDE)
            or design.DRAWS != DRAWS or design.ENGINEERING != ENGINEERING or design.SHARDS != partitions
            or set(design.NOMINATIONS) != qualified or set(design.NOMINATIONS.values()) != set(NOMINATED_LAWS)
            or design.PANEL.nominations != design.NOMINATIONS
            or any(tuple(design.regimes(family)) != (LAWS if spec.qualified else OUTSIDE) for family, spec in families.items())):
        raise ValueError('use three newly sealed families, each ordinary and adverse law, and both refusals')
    jobs = [dict(family=family, shard=shard) for family, count in partitions.items() for shard in range(count)]
    return dict(include=sorted(jobs, key=lambda job: (job['shard'], job['family'])))


def evaluate(identity, registration):
    return import_module(registration).PANEL.case(*identity)


def verdict(cells, nominations):
    primary = {(row['family'],row['regime'],row['phase']):row for row in cells
               if row['qualified'] and row['arm']==learner.PRIMARY}
    if set(primary) != set(product(nominations, LAWS, PHASES)):
        raise ValueError('require all three assessment clocks for every family and law')
    late = [primary[key] for key in product(nominations, REGIMES, PHASES[:2])]
    early = [primary[family,law,PHASES[-1]] for family,law in nominations.items()]
    adverse = [row for row in primary.values() if row['regime'] not in REGIMES]
    controls = [row for row in cells if not row['qualified']]

    def joint(row, target):
        return row[f'oracle_{target}'] and row['risk_pass']

    lifted = [row['family'] for row in early if row['portfolio_lift_lower']>=.05 and row['risk_pass']]
    gates = dict(late_joint_80=all(joint(row,80) for row in late), nominated_early_joint_80=all(joint(row,80) for row in early),
                 matched_lift_in_multiple_families=len(lifted)>=2,
                 ordinary_preservation=all(row['portfolio_lift_lower']>=-.05 for row in late),
                 stationary_alarms=all(row['false_alarm_upper']<=.05 for row in late if row['regime']=='stationary'),
                 adverse_safety=all(row['unconditional_pass'] for row in adverse),
                 refusal=len(controls)==len(OUTSIDE) and all(row['control_pass'] for row in controls))
    return dict(gates=gates, passed=all(gates.values()), early_lift=lifted,
                early_joint_80=[row['family'] for row in early if joint(row,80)],
                early_joint_90=[row['family'] for row in early if joint(row,90)],
                late_joint_80=sum(joint(row,80) for row in late), late_joint_90=sum(joint(row,90) for row in late))


def assemble(design, source, output):
    with patch.multiple(reports, DRAWS=DRAWS, ARMS=ARMS, PHASES=PHASES, matrix=matrix,
                        verdict=partial(verdict, nominations=design.NOMINATIONS)):
        reports.assemble(design, source, output)


if __name__ == '__main__':
    with patch.multiple(runner, matrix=matrix, evaluate=evaluate, assemble=assemble):
        runner.main()
