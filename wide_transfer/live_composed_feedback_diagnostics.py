"""Attribute recertification and withdrawals in authenticated live histories."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from csv import DictReader
from hashlib import sha256
import json
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import live_composed_feedback_study as study
from wide_transfer import readout_response_window_study as window
from wide_transfer import scoped_feedback_portfolio as source


def detail(sample):
    family,law,draw = sample['family'],sample['law'],int(sample['draw'])
    if not study.FAMILIES[family].qualified:
        return []
    original = window.Evaluation.case
    histories = []

    def capture(evaluator, *identity):
        full = original(evaluator,*identity)
        histories.append(full)
        return full

    with patch.object(window.Evaluation,'case',capture):
        compact = study.case((family,law,draw))
    actual = (json.dumps(compact,sort_keys=True,allow_nan=False,separators=(',',':'))+'\n').encode()
    if sha256(actual).hexdigest()!=sample['sha256']:
        raise ValueError('the attributed histories changed the signed scientific record')

    rows = []
    for arm,full in zip(study.ARMS,histories,strict=True):
        result = full['arms'][source.PRIMARY]
        switch, early = full['switch'],full['early_clock']
        alarms = [event['time']-switch for event in result['alarms'] if event['time']>=switch]
        for index,attempt in enumerate(result['receipt']['attempts']):
            fitted = attempt['fitted']
            audit = attempt['audit']
            repair = fitted.get('coherent_repair',{})
            fit = fitted.get('coherent_fit',{})
            rows.append(dict(family=family,law=law,draw=draw,arm=arm,attempt=index,
                             start_relative=attempt['start']-switch,finish_relative=attempt['finish']-switch,
                             first_alarm=min(alarms,default=None),before_early=attempt['finish']<=early,
                             branch=fitted.get('feedback_branch'),fit_charge=audit['start']-attempt['start'],
                             fit_positive=fit.get('positive'),fit_routes=fit.get('routed'),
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
