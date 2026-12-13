"""Replay a planned-interaction prior through signed historical monitoring receipts."""

import argparse
from collections import defaultdict
from csv import DictReader
from pathlib import Path
from statistics import mean, median

import numpy as np

from confirmatory.study import write_csv
from online_split_audit import lower_mean
from wide_transfer import adaptive_readout_study as study
from wide_transfer.adaptive_inspection_recovery_diagnostic import SHARDS
from wide_transfer.monitored_composition_transfer import MONITOR_TAIL, TOTAL
from wide_transfer.observable_cycle_archive_diagnostic import source_rows
from wide_transfer.persistent_event_recovery import BET_FRACTIONS, CumulativeLeaseMonitor
from wide_transfer.recurrent_failure_budget_development import FIT_CHARGE
from wide_transfer.panel import REGIMES


class ChargedPrior:
    """Mix the frozen request prior with a uniform prior on remaining charges."""

    def __init__(self, initial, anchor):
        self.initial, self.anchor = initial, anchor
        self.cursor, self.requests = initial-1, 0
        self.mass = TOTAL-initial+1
        self.request_wealth = np.zeros_like(BET_FRACTIONS)
        self.clock_wealth = np.zeros_like(BET_FRACTIONS)

    def add(self, start, raw):
        if not self.cursor < start < TOTAL:
            raise ValueError('monitor positions must strictly increase within the lease')
        self.requests += 1
        factor = 1-BET_FRACTIONS+BET_FRACTIONS*(1-raw)/(1-self.anchor)
        self.request_wealth = (self.request_wealth+1/(self.requests*(self.requests+1)))*factor
        self.clock_wealth = (self.clock_wealth+(start-self.cursor)/self.mass)*factor
        self.cursor = start
        request = float(self.request_wealth.mean())+1/(self.requests+1)
        clock = float(self.clock_wealth.mean())+(TOTAL-start)/self.mass
        return (request+clock)/2 >= 1/MONITOR_TAIL


def compare(row):
    receipt = row['arms'][study.ARMS[-1]]['receipt']
    launch = next((attempt for attempt in receipt['attempts'] if attempt['approved']), None)
    if launch is None or launch['finish'] >= row['switch']:
        return dict(regime=row['regime'], draw=row['draw'], eligible=False)
    initial, switch = launch['finish'], row['switch']
    family = row['family']
    modes = study.disclosed.protected.capability(study.disclosed.TASKS[family]).catalogue
    floor = study.disclosed.floor(family, row['regime'])
    ordinary = [raw for mode, raw, _, _ in launch['audit']['entry_evidence'] if mode == modes.ordinary]
    anchor = lower_mean(ordinary, MONITOR_TAIL)
    frozen, variant = CumulativeLeaseMonitor(anchor, floor, True), ChargedPrior(initial, anchor)
    first_alarm = next(((time, cause) for time, cause in receipt['alarms'] if time > initial), None)
    alarms_at, observed_alarm = None, None
    stops = dict((start, (finish, mode, all(valid for _, valid in checks)))
                 for start, finish, _, mode, checks in receipt['reset_receipts'])
    before, after = [], []
    for start, finished, finish, _, raw, opponent in receipt['monitored']:
        if start < initial:
            continue
        if first_alarm and finish > first_alarm[0]:
            break
        expected, mode, valid = stops[start]
        if expected != finish:
            raise ValueError('inconsistent charge for monitored evidence')
        cause = None
        faster = False
        if not valid:
            cause = 'mode_mismatch'
        elif raw < floor:
            cause = 'raw_loss'
        elif mode == modes.ordinary:
            cause = frozen.alarm(raw, opponent)
            faster = variant.add(start, raw)
            if finished < switch:
                before.append(raw)
            elif start >= switch:
                after.append(raw)
        if (faster or cause not in (None, 'return')) and alarms_at is None:
            alarms_at = finish
        if cause:
            observed_alarm = finish, cause
            break
    if first_alarm != observed_alarm:
        raise ValueError(f"the frozen first alarm must replay for {row['regime']}, {row['draw']}")
    old = first_alarm[0] if first_alarm else None
    if alarms_at is None or old is None or alarms_at >= old:
        saved = 0
    else:
        saved = old-alarms_at
    cap = study.FAMILIES[family].horizon+1
    def room(alarm):
        return min(FIT_CHARGE, TOTAL-100*cap-alarm) if alarm is not None else None
    return dict(regime=row['regime'], draw=row['draw'], eligible=True, before=len(before), after=len(after),
                alarm_before_switch=bool(alarms_at is not None and alarms_at < switch),
                late_saved=saved if alarms_at is not None and alarms_at >= switch else 0,
                original=min(old, TOTAL)-switch if old is not None else None,
                variant=alarms_at-switch if alarms_at is not None else None, old_budget=room(old),
                variant_budget=room(alarms_at), pre_payoff=mean(before) if before else None,
                post_payoff=mean(after) if after else None, floor=floor, anchor=anchor)


def report(archives, receipts, output):
    with receipts.open(newline='', encoding='utf-8') as stream:
        index = {int(row['shard']): row for row in DictReader(stream)
                 if row['family'] == study.MEMORY_FAMILY and row['engineering'] == 'False'}
    laws = defaultdict(list)
    seal = study.lock()
    for shard in SHARDS:
        for row in source_rows(archives, index[shard], shard, seal, registration=study, family=study.MEMORY_FAMILY):
            if row['regime'] in REGIMES:
                laws[row['regime']].append(compare(row))
    summaries = []
    for law, all_rows in sorted(laws.items()):
        if len({row['draw'] for row in all_rows}) != 64:
            raise ValueError('all 64 draws from the three registered shards are required')
        rows = [row for row in all_rows if row['eligible']]
        saved = [row['late_saved'] for row in rows if row['late_saved']]
        def average(key):
            present = [row[key] for row in rows if row[key] is not None]
            return mean(present) if present else None
        summary = dict(regime=law, draws=len(all_rows), eligible=len(rows), old_alarms=sum(row['original'] is not None for row in rows),
                       variant_alarms=sum(row['variant'] is not None for row in rows), earlier_after_switch=len(saved),
                       earlier_before_switch=sum(row['alarm_before_switch'] for row in rows),
                       mean_saved_with_gain=mean(saved) if saved else None, median_saved_with_gain=median(saved) if saved else None,
                       regained_15000=sum(row['late_saved'] and row['old_budget'] < 15000 <= row['variant_budget'] for row in rows),
                       mean_before=average('pre_payoff'), mean_after=average('post_payoff'), mean_anchor=average('anchor'))
        summaries.append(summary)
        print(summary, flush=True)
    write_csv(output, summaries)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('--archives', '--receipts', '--output'):
        parser.add_argument(name, required=True, type=Path)
    args = parser.parse_args()
    report(args.archives, args.receipts, args.output)
