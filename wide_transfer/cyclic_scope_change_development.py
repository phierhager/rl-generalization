"""Exercise the learned state monitor at unannounced mid-episode edits."""

import argparse
from collections import Counter
from pathlib import Path
from statistics import mean, median

from confirmatory.study import write_json
from wide_transfer import checked_cyclic_return as model
from wide_transfer import cyclic_readout_development as disclosed
from wide_transfer import local_scope_supplied_state as prior
from wide_transfer.live_replicated_scope_transfer_external_tasks import PhaseUnwrapping, TRACK
from wide_transfer.panel import REGIMES
from wide_transfer.scope_monitor_tasks import KEEP


TRACES = 96


def simulate(actor, law, identity, *, switch=None):
    task = PhaseUnwrapping(f'checked-phase-monitor:{prior.RESERVED}:{identity}', law)
    try:
        switch = 23 + 17 * identity % 79 if switch is None else switch
        first = task.reset(law, switch == 0, (0., 0.), (False, False))
        state = actor.features.start(actor.features.word(first))
        alarm, cause = (None, None) if state.valid else (0, 'reading')
        for age in range(task.horizon - 1):
            action = actor.command(actor.features.direction(state))
            word, raw, done = task.step(action, law, age >= switch)
            evidence = actor.features.word(word)
            state = actor.features.advance(state, action, evidence)
            if alarm is None and not state.valid and not done:
                alarm, cause = age + 1, 'reading' if evidence is None else 'transition'
            if done:
                if not task.baseline <= raw <= task.ceiling:
                    raise ValueError('the engineering replay must retain its protected return envelope')
                return dict(gain=(raw - task.baseline) / (task.ceiling - task.baseline), alarm=alarm,
                            switch=switch, cause=cause)
        raise ValueError('a phase replay must end at the credited horizon')
    finally:
        task.close()


def fit(law):
    source, commands, charged = disclosed.training(TRACK, law)
    return model.propose(source, commands, PhaseUnwrapping.horizon, KEEP), charged


def engineering():
    original, charge = fit('stationary')
    if original is None:
        raise ValueError('the engineering monitor needs a stationary cyclic state')
    rows = []
    for law in REGIMES:
        trials = [simulate(original, law, index) for index in range(TRACES)]
        before = sum(item['alarm'] is not None and item['alarm'] <= item['switch'] for item in trials)
        delays = [item['alarm'] - item['switch'] for item in trials
                  if item['alarm'] is not None and item['alarm'] > item['switch']]
        repaired, spent = (original, charge) if law == 'stationary' else fit(law)
        checks = repaired.features.fitted.checks if repaired is not None else None
        rows.append(dict(law=law, traces=TRACES, gain=mean(item['gain'] for item in trials),
                         pre_edit_alarms=before, post_edit_alarms=len(delays),
                         median_interactions_to_alarm=median(delays) if delays else None,
                         max_interactions_to_alarm=max(delays) if delays else None,
                         causes=dict(Counter(item['cause'] for item in trials if item['cause'])),
                         refit_checks=checks, refit_interactions=spent))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    write_json(args.output, engineering())
