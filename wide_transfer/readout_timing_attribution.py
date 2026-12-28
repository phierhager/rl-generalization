"""Summarize readout recovery and gains before and after a fresh certificate."""

import argparse
from collections import defaultdict
from functools import cache
from pathlib import Path
from statistics import mean, median

from confirmatory.study import write_csv
from online_study.__main__ import read_records
from wide_transfer import readout_decision_selection as study
from wide_transfer import readout_timing_repair as timing
from wide_transfer import sequential_readout_entry as entry
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.guarded_transfer import OPERATIONAL
from wide_transfer.recurrent_context_transfer_evaluation import EARLY_CLOCK, EARLY_WINDOW
from wide_transfer.reset_receipt_development import authenticated_reset


def first_after_edit(record):
    return next((item['end'] for item in record['attempts'] if item['post_edit'] and item['approved']), None)


@cache
def full_duration_repair_minimum(task):
    panel = study.FAMILIES[task]
    family = panel.MEMORY_FAMILY
    world = panel.Episodes(family, 'stationary', 0, 'readout-admission-accounting')
    try:
        capability = world.pressure_capability()
        pressure = sum(mode != capability.catalogue.ordinary for mode in entry.schedule(capability, 'accounting'))
        ceiling = panel.ceiling(family, 'stationary')
        ordinary = next(n for n in range(1, entry.GAIN_RESERVE+1) if entry.gain_lower((ceiling,)*n, world.baseline)>0.)
        actor = DeadlineController(panel.reference(world))
        _, _, duration, verified = authenticated_reset(world, study.checked_trials(world), actor,
                                                       capability.catalogue.ordinary, world.baseline, lambda _: world.raw)
        if not verified or duration != world.interface.horizon:
            raise ValueError('the accounting requires a full authenticated terminal episode')
        return (len(timing.assignment(2, 'accounting'))+pressure+ordinary)*duration
    finally:
        world.close()


def describe(rows, arm, phase):
    certified, remaining, detected, recertified, repair = [], [], [], [], []
    early_delays = []
    for row in rows:
        record, clock = row['arms'][arm], row['clocks'][phase]
        time = first_after_edit(record)
        early_delays.append(EARLY_WINDOW if time is None else min(EARLY_WINDOW, time-row['switch']))
        alarm = next((item['time'] for item in record['alarms'] if row['switch'] <= item['time'] <= clock), None)
        if alarm is not None:
            detected.append(alarm-row['switch'])
        if time is not None and time <= clock:
            recertified.append(time-row['switch'])
            certified.append(record['gain'][phase])
            if alarm is not None and alarm <= time:
                repair.append(time-alarm)
        else:
            remaining.append(record['gain'][phase])
    clipped = mean(early_delays) if phase == EARLY_CLOCK else None
    full_duration = (full_duration_repair_minimum(rows[0]['task'])
                     if phase == EARLY_CLOCK and arm == 'timing_repair' else None)
    return dict(task=rows[0]['task'], family=rows[0]['family'], law=rows[0]['law'], arm=arm,
                phase=phase, draws=len(rows), detected=len(detected), newly_certified=len(certified),
                median_detection=median(detected) if detected else None,
                median_recertification=median(recertified) if recertified else None,
                median_alarm_to_certificate=median(repair) if repair else None,
                mean_when_fresh=mean(certified) if certified else None,
                mean_without_fresh=mean(remaining) if remaining else None,
                total_gain=mean([*certified,*remaining]), mean_clipped_early_delay=clipped,
                maximum_fresh_early_gain=OPERATIONAL*(1.-clipped/EARLY_WINDOW) if clipped is not None else None,
                full_duration_repair_minimum=full_duration,
                instant_detection_gain_cap=(OPERATIONAL*max(0., 1.-full_duration/EARLY_WINDOW)
                                            if full_duration is not None else None))


def analyze(source, output):
    grouped = defaultdict(list)
    for path in sorted(source.rglob('*.jsonl.gz')):
        for row in read_records(path):
            if row['law'] != 'stationary':
                grouped[row['task'],row['law']].append(row)
    if not grouped:
        raise ValueError('provide signed live timing sources with a change')
    results = [describe(rows, arm, phase) for _, rows in sorted(grouped.items())
               for arm in sorted(rows[0]['arms']) for phase in sorted(rows[0]['clocks'])]
    write_csv(output, results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    analyze(**vars(parser.parse_args()))
