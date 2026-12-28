"""Attribute repair time in signed observation binding service histories."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import sha256
from importlib import import_module
from pathlib import Path

from confirmatory.study import read_csv, write_csv
from wide_transfer import observation_binding_live_development as study
from wide_transfer import verify_live_observation_binding as registered
from wide_transfer.verify import ROOT


OUTCOMES = ROOT / 'wide_transfer/observation-binding-live-development-outcomes.csv'


def selected_cases():
    return [(name, identity) for name, identity in study.binding.cases(registered.FIRST_DRAW, registered.DRAWS)
            if identity[1] == 'observation' or identity[:2] == ('irreversible_delayed_stack_moment', 'objective')]


def attribute(case, signed):
    design, identity = case
    family, law, draw = identity
    panel = import_module(design)
    rows = []
    for arm in study.ARMS:
        header, trace = study.collect(panel, identity, arm, study.NAMESPACE)
        wire = json.dumps(trace, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
        digest = sha256(wire).hexdigest()
        if signed[family, law, draw, arm] != digest:
            raise ValueError('repair attribution must reproduce the verified service history')
        switch, early = header['switch'], header['clocks']['early']
        available = [trial for trial in trace['trials'] if trial['approval'] and trial['finish'] < switch]
        alarms = [(time, cause) for time, cause in trace['alarms'] if time >= switch]
        attempts = [trial for trial in trace['trials'] if trial['start'] >= switch]
        repairs = [trial for trial in attempts if trial['approval']]
        event = dict(family=family, law=law, draw=draw, arm=arm, trace_sha256=digest, switch=switch,
                     early_delay=early-switch, approved_before=bool(available),
                     first_alarm_delay=alarms[0][0]-switch if alarms else None,
                     first_alarm_reason=alarms[0][1] if alarms else None,
                     first_fit_delay=attempts[0]['start']-switch if attempts else None,
                     repaired=bool(repairs), early_gain=trace['scores']['early']['gain'], final_gain=trace['scores']['final']['gain'])
        if repairs:
            first = repairs[0]
            start, finish = first['start'], first['finish']
            fitting, audit = first['fit_charge'], first['audit_charge']
            binding = next((binding for binding in trace['binding_events'] if binding['start'] == start), None)
            event.update(approval_delay=finish-switch, wait_before_success=start-switch, fitting=fitting, audit=audit,
                         other=finish-start-fitting-audit, shortlisted_binding=bool(binding and binding['mode'] == 'bound'),
                         successful_route=first['route'], in_time=finish <= early,
                         fits_before=next(i for i, trial in enumerate(attempts) if trial['start'] == start),
                         earliest_same_charge=finish-start <= early-switch,
                         zero_fitting_same_wait=finish-fitting <= early,
                         zero_audit_same_wait=finish-audit <= early)
        rows.append(event)
    return rows


def run(output, workers):
    signed = {registered.key(row): row['trace_sha256'] for row in read_csv(OUTCOMES)}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = [row for group in pool.map(partial(attribute, signed=signed), selected_cases()) for row in group]
    write_csv(output, rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    run(**vars(parser.parse_args()))
