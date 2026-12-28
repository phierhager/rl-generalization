"""Replay within-episode procurement changes after checked inventory learning."""

import argparse
from dataclasses import replace
from itertools import product
from pathlib import Path
from statistics import mean, median

from confirmatory.study import write_json
from wide_transfer import first_disagreement_comparison as scope
from wide_transfer import procurement_learned_scope_development as dev
from wide_transfer import procurement_terminal_evidence as stock

CALIBRATION, TEST = 64, 96


def simulate(actor, seed, law, switch, *, retract=True):
    task = stock.task.QuotaProcurement(seed,law)
    word = task.reset(law,False,(0.,0.),(False,False))
    context = actor.representation.start((word,))
    contradicted, result, events, active_nonreference = None, None, 0, 0
    for age in range(task.horizon-1):
        active = age >= switch
        if active and age in task.events:
            events += 1
        public = context if retract else replace(context,contradicted=False)
        choice = actor.action(public,task.horizon-age)
        word, reward, done = task.step(choice,law,active)
        active_nonreference += active and choice != stock.KEEP
        if done:
            result = (reward-task.baseline)/(task.ceiling-task.baseline)
            break
        context = actor.representation.advance(context,choice,(word,))
        if context.contradicted and contradicted is None:
            contradicted = age+1
    if result is None:
        raise ValueError('the exact replay must terminate on the protected horizon')
    if contradicted is not None and contradicted <= switch:
        raise ValueError('a check signaled before the disclosed arbitrary edit')
    return dict(gain=result, alarm=contradicted, remaining_offers=events, post_edit_nonreference=active_nonreference)


def run():
    fit_seed = 'disclosed-inventory-composition:stationary:0'
    def fit(trials, capability):
        return dev.learn(trials,capability,'set_valued_scope',fit_seed)
    fitted, charged = scope.protected(stock.panel, stock.task.BUNDLES, 'stationary', f'{fit_seed}:fit',
                                      dev.SCOUT+dev.TARGET, fit)
    if fitted.model is None:
        raise ValueError('the disclosed clock replay requires one fitted mechanism')
    actor = fitted.actor
    horizon = stock.task.QuotaProcurement.horizon
    calibration = [simulate(actor,f'disclosed-inventory-clock:calibration:{i}','stationary',horizon)['gain']
                   for i in range(CALIBRATION)]
    terminal_alarm_threshold = min(calibration)
    rows = {}
    for law in ('stationary','dynamics','objective','observation','actions'):
        data = []
        for i in range(TEST):
            switch = horizon if law == 'stationary' else 21+(29*i)%91
            seed = f'disclosed-inventory-clock:held:{i}'
            monitored = simulate(actor,seed,law,switch)
            unmonitored = simulate(actor,seed,law,switch,retract=False)
            alarmed = monitored['alarm'] is not None
            if law == 'stationary' and monitored != unmonitored:
                raise ValueError('with no edit, the structural monitor must preserve the same decisions')
            data.append(dict(edit=switch, **monitored, gain_without_withdrawal=unmonitored['gain'],
                             terminal_alarm=not alarmed and monitored['gain'] < terminal_alarm_threshold))
        delays = [row['alarm']-row['edit'] for row in data if row['alarm'] is not None]
        rows[law]=dict(history_count=len(data), state_alarms=len(delays), terminal_only_alarms=sum(row['terminal_alarm'] for row in data),
                       median_detected_delay=median(delays) if delays else None,max_detected_delay=max(delays,default=None),
                       gain=mean(row['gain'] for row in data), gain_without_withdrawal=mean(row['gain_without_withdrawal'] for row in data),
                       no_remaining_offers=sum(row['remaining_offers']==0 for row in data))
    return dict(fit=charged,calibration_count=CALIBRATION,terminal_threshold=terminal_alarm_threshold,cases=rows)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    write_json(args.output,run())
