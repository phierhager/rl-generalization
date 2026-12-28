"""Attribute recertification and withdrawals in authenticated live histories."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from csv import DictReader
from hashlib import sha256
import json
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import persistent_report_external_panel as design
from wide_transfer import persistent_report_external_study as study
from wide_transfer import persistent_report_filter as filter_model
from wide_transfer import persistent_report_portfolio as portfolio
from wide_transfer import readout_response_window_study as window
from wide_transfer import scoped_feedback_portfolio as source


def detail(sample):
    family,law,draw = sample['family'],sample['law'],int(sample['draw'])
    if not design.FAMILIES[family].qualified:
        return []
    original = window.Evaluation.case
    histories = []

    def capture(evaluator, *identity):
        full = original(evaluator,*identity)
        histories.append(full)
        return full

    with patch.object(window.Evaluation,'case',capture):
        compact = study.evaluate((family,law,draw),design.__name__)
    actual = (json.dumps(compact,sort_keys=True,allow_nan=False,separators=(',',':'))+'\n').encode()
    if sha256(actual).hexdigest()!=sample['sha256']:
        raise ValueError('the attributed histories changed the signed scientific record')

    rows = []
    for arm,full in zip(study.ARMS,histories,strict=True):
        result = full['arms'][source.PRIMARY]
        switch, early = full['switch'],full['early_clock']
        floor = full['baseline']['value']
        alarms = [event['time']-switch for event in result['alarms'] if event['time']>=switch]
        for index,attempt in enumerate(result['receipt']['attempts']):
            fitted = attempt['fitted']
            audit = attempt['audit']
            repair = fitted.get('coherent_repair',{})
            fit = fitted.get('coherent_fit',{})
            transition = fitted.get('transition_fit',{})
            transitions = transition.get('receipts',())
            scout = fitted.get('feedback_scout',())
            rules = attempt['rules']
            mode = rules[0][0][1] if rules else None
            report_source = filter_model.Source(*rules[0][0][2][0][1][0]) if mode == portfolio.MODE else None
            rows.append(dict(family=family,law=law,draw=draw,arm=arm,attempt=index,
                             start_relative=attempt['start']-switch,finish_relative=attempt['finish']-switch,
                             first_alarm=min(alarms,default=None),before_early=attempt['finish']<=early,
                             branch=fitted.get('feedback_branch'),fit_charge=audit['start']-attempt['start'],
                             fit_positive=fit.get('positive'),fit_routes=fit.get('routed'),
                             history_model=fit.get('history_model'),
                             ready_set=fit.get('ready_set'),
                             numeric_transition='numeric_transition' in fitted,
                             two_tick_model='two_tick_model' in fitted,
                             latency_source=fit.get('checked_timing'),
                             catalogue_bank=fit.get('catalogue_size',fit.get('catalogue_check',{}).get('catalogue_size')),
                             selected_catalogue=fit.get('selected'),
                             report_filter=fit.get('checked_filter'),
                             report_fit_lift=fit.get('source_lift',fit.get('filter_check',{}).get('source_lift')),
                             report_command=report_source.producer if report_source else None,
                             report_persistence=report_source.persistence if report_source else None,
                             report_correctness=report_source.correctness if report_source else None,
                             actual_quota=transition.get('reset_quota'),
                             mode=mode,
                             rejected_history=fit.get('rejected_history'),
                             history_proposals=fit.get('proposed'),
                             scout_positive=sum(raw>floor and valid for raw,_,valid,_,_ in scout),
                             transition_trials=len(transitions),
                             transition_positive=sum(raw>floor and valid for raw,_,valid in transitions),
                             transition_status=transition.get('status'),
                             terminal_plan_support=fitted.get('terminal_plan',{}).get('support'),
                             ordered_events=fit.get('ordered_events',False),
                             repeated_pressure=audit.get('timing_pressure',audit.get('planned_pressure_repeats')),
                             inspected_scope='coherent_scope_check' in fitted,
                             screened_archive='coherent_repair' in fitted,
                             selected_archive=repair.get('selected') is not None,
                             screened_transition='transition_repair' in fitted,admission=audit['status'],
                             approved=attempt['approved']))
    return rows


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('replays',type=Path)
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    with args.replays.open(newline='') as handle:
        samples = list(DictReader(handle))
    with ProcessPoolExecutor(max_workers=4) as pool:
        write_csv(args.output,[row for result in pool.map(detail,samples) for row in result])
