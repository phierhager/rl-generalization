"""Replay a cumulative gain alarm on the disclosed event-feedback engineering stream."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from online_split_audit import BET_FRACTIONS, lower_mean
from wide_transfer.monitored_composition_transfer import MONITOR_TAIL, WATCH_BLOCK
from wide_transfer.persistent_event_feedback_development import ARMS, ENGINEERING, MEMORY_FAMILY, evaluate
from wide_transfer.recurrent_screen_panel import MODES


LAWS = 'stationary', 'objective', 'actions'


def shadow(row):
    ledger = row['arms'][ARMS[-1]]
    receipt = ledger['receipt']
    initial = receipt['attempts'][0]
    if not initial['approved']:
        raise ValueError('the engineering comparison needs the original admitted controller')
    first_alarm = ledger['alarms'][0] if ledger['alarms'] else None
    cutoff = min(row['clocks'][-1], first_alarm['time']) if first_alarm else row['clocks'][-1]
    ordinary = MODES[0]
    admission = [raw for mode, raw, _, _ in initial['audit']['entry_evidence'] if mode == ordinary]
    anchor = lower_mean(admission, MONITOR_TAIL)
    requested = {start for start, _, _, mode, _ in receipt['reset_receipts'] if mode == ordinary}
    stream = [(start, finish, value) for start, _, finish, _, value, _ in receipt['monitored']
              if start in requested and finish <= cutoff]

    wealth = np.zeros_like(BET_FRACTIONS)
    alarm = None
    for t, (_, finish, value) in enumerate(stream, 1):
        weight = 1. / (t*(t+1))
        factor = 1. - BET_FRACTIONS + BET_FRACTIONS*((1.-value)/(1.-anchor))
        wealth = (wealth+weight)*factor
        if alarm is None and mean(wealth)+1./(t+1) >= 1./MONITOR_TAIL:
            alarm = finish

    bounds = []
    for end in range(WATCH_BLOCK, len(stream)+1, WATCH_BLOCK):
        block = [1.-payout for _, _, payout in stream[end-WATCH_BLOCK:end]]
        index = end//WATCH_BLOCK
        bounds.append(1.-lower_mean(block, MONITOR_TAIL/(index*(index+1))))
    old = [value for _, end, value in stream if end <= row['switch']]
    after = [value for start, _, value in stream if start >= row['switch']]
    return dict(law=row['regime'], draw=row['draw'], switch=row['switch'], original_alarm=first_alarm['time'] if first_alarm else None,
                original_cause=first_alarm['cause'] if first_alarm else None, available_until=cutoff, anchor=anchor,
                first_shadow_alarm=alarm, shadow_delay=None if alarm is None else alarm-row['switch'],
                lowest_block_upper=min(bounds) if bounds else None, before_requests=len(old), after_requests=len(after),
                before_return=mean(old) if old else None, after_return=mean(after) if after else None)


def case(law):
    return shadow(evaluate((MEMORY_FAMILY, law, ENGINEERING)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    output = parser.parse_args().output
    with ProcessPoolExecutor(max_workers=3) as pool:
        write_csv(output, list(pool.map(case, LAWS)))
