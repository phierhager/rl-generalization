"""Check external motion task headroom without invoking a learner."""

from itertools import product
from math import prod
from statistics import mean
from unittest.mock import patch

from wide_transfer import persistent_event_external_panel as fixtures
from wide_transfer.combined_external_panel import capability
from wide_transfer.guarded_transfer import OPERATIONAL
from wide_transfer.panel import REGIMES
from wide_transfer.recurrent_failure_budget_development import pressure
from wide_transfer.recurrent_screen_evaluation import DESIGN_RISK, INTERVALS
from wide_transfer.scope_monitor_evaluation import LAWS


DRAWS = 96


def evidence(panel):
    rows = []
    seed_prefix = f'{panel.NAMESPACE}:public-witness'
    with patch.multiple(fixtures, Episodes=panel.Episodes, FAMILIES=panel.FAMILIES,
                        Witness=panel.Witness, ceiling=panel.ceiling):
        for family, nomination in panel.NOMINATIONS.items():
            task = panel.TASKS[family]
            plan = pressure(capability(task).catalogue)
            shares = tuple(min(OPERATIONAL, plan.operation_cap(limit)) for limit in INTERVALS)
            share = min(shares)
            risk = 1. - prod(1. - plan.first_loss_bound(value) for value in shares)
            faults = sum(fixtures.scope_fixture(family, f'{seed_prefix}:pressure:{draw}') for draw in range(16))
            if risk > DESIGN_RISK + 1e-12 or faults != 16:
                raise ValueError(f'{family} requires independently protected matched delayed faults')
            fixtures.fixed_trial(family, 'stationary', f'{seed_prefix}:bad-ticket', panel.Witness(family), None, wrong=True)
            for draw in range(4):
                actor = panel.Witness(family, 'stationary')
                stationary, objective = (fixtures.fixed_trial(family, law, f'{seed_prefix}:goal:{draw}', actor, 0)
                                         for law in ('stationary', 'objective'))
                if stationary.public != objective.public:
                    raise ValueError(f'{family} objective change must preserve the same fixed-policy readings')
            for law, stratum in product(LAWS, range(4)):
                controllers = [('reference', panel.Witness(family)), ('current_law', panel.Witness(family, law))]
                if law == nomination:
                    controllers.append(('stationary_incumbent', panel.Witness(family, 'stationary')))
                for label, policy in controllers:
                    trials = [fixtures.fixed_trial(family, law, f'{seed_prefix}:{draw}', policy, stratum)
                              for draw in range(DRAWS)]
                    gain = (mean(trial.raw for trial in trials)-task.baseline) / (task.ceiling-task.baseline)
                    if label == 'reference' and any(trial.raw != task.baseline for trial in trials):
                        raise ValueError(f'{family} must preserve the fixed reference in {law}')
                    if label == 'current_law' and law in REGIMES and (gain < .90 or share*gain < .83):
                        raise ValueError(f'{family} {law} has insufficient public-information headroom ({gain:.3f})')
                    if label == 'stationary_incumbent' and gain > .70:
                        raise ValueError(f'{family} {law} requires a consequential edit ({gain:.3f})')
                    rows.append(dict(family=family, law=law, stratum=stratum, policy=label, trials=len(trials),
                                     raw_gain_fraction=gain, protected_gain_fraction=share*gain,
                                     raw_losses=sum(trial.raw < task.baseline for trial in trials),
                                     paid_losses=sum(trial.paid < task.baseline for trial in trials),
                                     matched_faults=faults, operational_risk_limit=risk))
    return rows
