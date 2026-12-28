"""Preserve supported history options and accumulate evidence of a return decline."""

from unittest.mock import patch

import numpy as np

from online_split_audit import BET_FRACTIONS
from wide_transfer import persistent_event_feedback as events
from wide_transfer import persistent_event_feedback_development as evidence
from wide_transfer import recurrent_randomized_service as initial
from wide_transfer.exploration_gate_development import permits_exploration
from wide_transfer.monitored_composition_transfer import MONITOR_TAIL
from wide_transfer.recurrent_service_online import LeaseMonitor


MIN_RENEWALS_PER_FOLD = 6
RETAINED_PROPOSAL = evidence.BUILDERS['retained_events']


def recurrent_group(histories):
    folds = histories[::2], histories[1::2]
    groups = events.disjoint_event_groups(*folds, tolerance=1)
    return any(all(sum(len(set(group).intersection(history)) > 1 for history in fold) >= MIN_RENEWALS_PER_FOLD
                   for fold in folds) for group in groups)


def build(world, reference, capability, deadline, seed, floor, score):
    """Share the original metered discovery before selecting a feedback representation."""
    if capability is None or not permits_exploration(world.interface, floor):
        raise ValueError('choosing a feedback representation requires protected reference trajectories')
    start = world.spent
    history, raw = [], {}

    def collect(trial):
        history.append(trial)
        raw[id(trial)] = score(trial)
        return raw[id(trial)]

    discovered = initial.discover(world, reference, capability, deadline, floor, collect)
    discovery_charge = world.spent-start
    readings = [(trial.observation, *(step.observation for _, _, step in trial.trace if not step.done))
                for trial in history]
    prefixes = [episode[:2] for episode in readings if len(episode) >= 2]
    split = initial.supported_split(prefixes)
    retain = split is None and recurrent_group(readings)
    module = events if retain else initial
    propose = RETAINED_PROPOSAL if retain else initial.build

    def shared_discovery(_world, _reference, _capability, _deadline, _floor, observer):
        for trial in history:
            observer(trial)
        return discovered

    def recorded_score(trial):
        trial_id = id(trial)
        return raw[trial_id] if trial_id in raw else score(trial)

    with patch.object(module, 'discover', shared_discovery):
        choices, status, receipt = propose(world, reference, capability, deadline, seed, floor, recorded_score)
    return choices, status, dict(receipt, start=start, global_charge=discovery_charge+receipt['global_charge'],
                                  retained_branch=retain, supported_initial_split=split is not None,
                                  shared_discovery_charge=discovery_charge)


class CumulativeReturn:
    """Watch one admitted policy under the same calibrated anchor and error allowance."""

    def __init__(self, anchor):
        self.anchor = anchor
        self.requests = 0
        self.wealth = np.zeros_like(BET_FRACTIONS)

    def add(self, value):
        self.requests += 1
        t = self.requests
        weight = 1./(t*(t+1))
        factor = 1.-BET_FRACTIONS + BET_FRACTIONS*((1.-value)/(1.-self.anchor))
        self.wealth = (self.wealth+weight)*factor
        return float(self.wealth.mean())+1./(t+1) >= 1./MONITOR_TAIL


class CumulativeLeaseMonitor(LeaseMonitor):
    def __init__(self, anchor, floor, gain_watch):
        super().__init__(anchor, floor, gain_watch)
        self.absolute = CumulativeReturn(anchor)
