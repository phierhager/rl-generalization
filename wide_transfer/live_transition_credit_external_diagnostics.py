"""Locate entrance, admission and recovery gaps in verified sampled histories."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from csv import DictReader
from hashlib import sha256
import json
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import live_transition_credit_external_panel as registration
from wide_transfer import readout_response_window_study as window
from wide_transfer import monitored_composition_evaluation as availability


def summarize(sample):
    family, law, draw = sample['family'], sample['law'], int(sample['draw'])
    original = window.Evaluation.case
    summary = []

    def record(evaluation, *identity):
        full = original(evaluation, *identity)
        if not registration.FAMILIES[family].qualified:
            return full
        switch = full['switch']
        floor = full['baseline']['value']
        for arm, result in full['arms'].items():
            preceding = availability.live_at(result['timeline'], switch - 1)
            final = full['clocks'][-1]
            alarms = [event['time'] - switch for event in result['alarms'] if event['time'] >= switch]
            for number, attempt in enumerate(result['receipt']['attempts']):
                fitted, audit = attempt['fitted'], attempt['audit']
                transition = fitted.get('transition_fit', {})
                repair = fitted.get('transition_repair', {})
                resets = transition.get('receipts', ())
                summary.append(dict(family=family, law=law, draw=draw, arm=arm, attempt=number,
                                    start_relative=attempt['start'] - switch, finish_relative=attempt['finish'] - switch,
                                    initially_live_at_edit=bool(preceding), first_post_edit_alarm=min(alarms, default=None),
                                    final_live=bool(availability.live_at(result['timeline'], final)),
                                    proposed=attempt['rules'] is not None, approved=attempt['approved'],
                                    audit_status=audit['status'], transition_status=transition.get('status'),
                                    transition_labels=transition.get('states'), transition_resets=len(resets),
                                    positive_resets=sum(raw > floor for raw, _, valid in resets if valid),
                                    below_floor_resets=sum(raw < floor for raw, _, valid in resets if valid),
                                    different_payouts=len({raw for raw, _, valid in resets if valid}),
                                    cadence_boundaries=len(transition.get('boundaries', ())),
                                    repair_checked=len(repair.get('resets', ())),
                                    chosen_in_repair=repair.get('chosen'),
                                    fit_metered=attempt['audit']['start'] - attempt['start']))
        return full

    with patch.object(window.Evaluation, 'case', record):
        compact = registration.PANEL.case(family, law, draw)
    wire = (json.dumps(compact, sort_keys=True, allow_nan=False, separators=(',', ':'))+'\n').encode()
    if sha256(wire).hexdigest() != sample['sha256']:
        raise ValueError(f'original sampled outcome changed for {family}/{law}/{draw}')
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('replays', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    with args.replays.open(newline='') as handle:
        samples = list(DictReader(handle))
    with ProcessPoolExecutor(max_workers=4) as pool:
        write_csv(args.output, [stage for results in pool.map(summarize, samples) for stage in results])
