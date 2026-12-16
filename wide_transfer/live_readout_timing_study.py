"""Qualify readout timing repair on fresh, unannounced edits to disclosed tasks."""

from statistics import mean, median
from types import SimpleNamespace
from unittest.mock import patch

from wide_transfer import live_readout_decision_development as live
from wide_transfer import live_readout_timing_development as comparison
from wide_transfer import local_effect_composition_study as intervals
from wide_transfer import ranking_feature_selection_study as base
from wide_transfer import readout_decision_selection_study as cli
from wide_transfer.study import upper_binomial
from wide_transfer.verify import ROOT


SHARDS, HARM_TAIL = 8, .00025
PHASES = live.portfolio.PHASES
TRIAL = SimpleNamespace(FAMILIES=live.decision.FAMILIES, LAWS=live.LAWS, ARMS=comparison.ARMS,
                        DRAWS=tuple(range(1972200,1972456)), ENGINEERING=1972999,
                        case=comparison.case, matrix=comparison.matrix)
LOCK = ROOT/'wide_transfer/live-readout-timing-lock.json'
SOURCES = (
    'WIDE_TRANSFER_LIVE_READOUT_TIMING.md',
    '.github/workflows/wide-transfer-live-readout-timing.yml',
    'wide_transfer/live_readout_timing_study.py',
    'wide_transfer/live_readout_timing_development.py',
    'wide_transfer/live_readout_decision_development.py',
    'wide_transfer/readout_timing_repair.py',
    'wide_transfer/readout-decision-selection-lock.json',
    'wide_transfer/composable-effect-portfolio-learner-lock.json',
    'wide_transfer/composable-effect-external-lock.json',
    'wide_transfer/observed-effect-external-lock.json',
)


def phase_cell(rows, arm, phase):
    measured = [row['arms'][arm] for row in rows]
    gains = [item['gain'][phase] for item in measured]
    controls = [row['arms'][TRIAL.ARMS[0]]['gain'][phase] for row in rows]
    clocks = [row['clocks'][phase] for row in rows]
    exposure = sum(item['exposure'][phase] for item in measured)
    harm = sum(item['harm'][phase] for item in measured)
    joint = sum(item['harm'][phase] and item['exposure'][phase] for item in measured)
    conditional = upper_binomial(joint, exposure, HARM_TAIL) if exposure else None
    operational = sum(any(loss <= clock for loss in item['live_losses'])
                      for item, clock in zip(measured, clocks, strict=True))
    paid = sum(item['paid_loss'] for item in measured)
    risk = max(upper_binomial(value, len(rows), HARM_TAIL) for value in (harm, operational, paid))
    risk_pass = risk <= .05 and conditional is not None and conditional <= .05
    result = dict(offered=mean(gains), exposure=exposure, harms=harm, operational_losses=operational,
                  unconditional_upper=risk, conditional_upper=conditional, risk_pass=risk_pass,
                  gain_lower=intervals.bounded_lower(gains),
                  lift_lower=intervals.bounded_lower([a-b for a,b in zip(gains,controls,strict=True)]))
    for target in (80, 90):
        result[f'joint_{target}'] = risk_pass and intervals.bounded_lower([value-target/100 for value in gains]) > 0
    return {f'{phase}_{key}':value for key,value in result.items()}


def cell(rows, arm):
    timings, false_alarms = [], 0
    for row in rows:
        record = row['arms'][arm]
        changes = [item['end']-row['switch'] for item in record['attempts'] if item['approved'] and item['post_edit']]
        if changes:
            timings.append(min(changes))
        false_alarms += any(row['law']=='stationary' or a['time'] < row['switch'] for a in record['alarms'])
    result = dict(family=rows[0]['family'], task=rows[0]['task'], law=rows[0]['law'], arm=arm, draws=len(rows),
                  recertified=len(timings), median_recertification=median(timings) if timings else None,
                  rebound_draws=sum(any(item['timing_status']=='rebound' for item in row['arms'][arm]['attempts'])
                                     for row in rows),
                  false_alarms=false_alarms, false_alarm_upper=upper_binomial(false_alarms,len(rows),HARM_TAIL))
    for phase in PHASES:
        result.update(phase_cell(rows, arm, phase))
    return result


def verdict(cells):
    rows = [row for row in cells if row['arm'] == TRIAL.ARMS[1]]
    late = [(row, phase) for row in rows for phase in PHASES[:2]]
    edited = [row for row in rows if row['law']=='dynamics']
    early = PHASES[-1]
    gates = dict(late_gain_and_harm=all(row[f'{phase}_joint_80'] for row,phase in late),
                 early_gain_and_harm=all(row[f'{early}_joint_80'] for row in edited),
                 early_paired_lift=all(row[f'{early}_lift_lower'] >= .15 for row in edited),
                 preservation=all(row[f'{phase}_lift_lower'] >= -.05 for row,phase in late
                                  if row['law']!='dynamics'),
                 stationary_alarms=all(row['false_alarm_upper'] <= .05 for row in rows if row['law']=='stationary'))
    return dict(passed=all(gates.values()), gates=gates,
                late_joint_80=sum(row[f'{phase}_joint_80'] for row,phase in late),
                late_joint_90=sum(row[f'{phase}_joint_90'] for row,phase in late),
                early_dynamics_joint_80=sum(row[f'{early}_joint_80'] for row in edited),
                early_dynamics_joint_90=sum(row[f'{early}_joint_90'] for row in edited))


def registration():
    return patch.multiple(base, SHARDS=SHARDS, LOCK=LOCK, SOURCES=SOURCES, trial=TRIAL, cell=cell, verdict=verdict)


if __name__ == '__main__':
    with patch.object(cli, 'registration', registration):
        cli.main()
