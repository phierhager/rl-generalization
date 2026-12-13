"""Compare shorter entry anchors on the same signed protected service histories."""

import argparse
from collections import defaultdict
from csv import DictReader
from pathlib import Path
from statistics import mean, median

from confirmatory.study import write_csv
from online_split_audit import lower_mean
from wide_transfer import budget_clock_watch as clock_watch
from wide_transfer import predictable_lease_watch as predictable
from wide_transfer import readout_external_repair_delay as previous
from wide_transfer import repeated_readout_external_panel as panel
from wide_transfer.monitored_composition_transfer import MONITOR_TAIL
from wide_transfer.observable_cycle_archive_diagnostic import source_rows


def examine(row):
    receipt = row['arms'][previous.ARM]['receipt']
    first, *_ = receipt['service']
    release, index, _ = first
    audit = receipt['attempts'][index]['audit']
    floor = row['baseline']['value']
    mode = panel.protected.capability(panel.TASKS[row['family']]).catalogue.ordinary
    count, charge = previous.first_positive_charge(audit['entry_evidence'], floor, mode)
    entry = [value for observed, value, _, _ in audit['entry_evidence'] if observed == mode][:count]
    original = next((end for end, _ in receipt['alarms'] if end >= release), None)
    cutoff = row['clocks'][-1]
    if original is not None:
        cutoff = min(cutoff, original)
    checked = {start for start, _, _, observed, receipts in receipt['reset_receipts']
               if observed == mode and all(valid for _, valid in receipts)}
    fixed = clock_watch.ChargedPrior(release, lower_mean(entry, MONITOR_TAIL))
    start = None
    updated = predictable.PredictableReturn(release, entry, lambda: start)
    fixed_alarm = updated_alarm = None
    for start, _, finish, _, value, _ in receipt['monitored']:
        if start >= release and finish <= cutoff and start in checked and value >= floor:
            if fixed_alarm is None and fixed.add(start, value):
                fixed_alarm = finish
            if updated_alarm is None and updated.add(value):
                updated_alarm = finish
    return dict(switch=row['switch'], fixed_alarm=fixed_alarm, updated_alarm=updated_alarm,
                original_alarm=original if original is not None and original <= cutoff else None,
                ordinary_entry_prefix=count, entry_charge_prefix=charge, common_end=cutoff)


def report(archives, receipts, output):
    with receipts.open(newline='', encoding='utf-8') as stream:
        sources = {(row['family'], int(row['shard'])): row for row in DictReader(stream) if row['engineering'] == 'False'}
    signature = panel.lock()
    result = defaultdict(dict)
    for family, nomination in panel.NOMINATIONS.items():
        for shard in previous.SHARDS:
            for row in source_rows(archives, sources[family, shard], shard, signature, registration=panel, family=family):
                if row['regime'] in ('stationary', nomination):
                    result[family, row['regime']][row['draw']] = examine(row)
    if len(result) != 6 or any(len(cases) != 48 for cases in result.values()):
        raise ValueError('the comparison requires every prespecified stationary and nominated draw')
    entries = []
    for (family, law), records in sorted(result.items()):
        cases = list(records.values())
        measures = {}
        for method in ('fixed', 'updated', 'original'):
            deltas = [case[method+'_alarm']-case['switch'] for case in cases if case[method+'_alarm'] is not None]
            late = [delta for delta in deltas if delta >= 0]
            measures.update({f'{method}_alarms': len(deltas), f'{method}_before_switch': len(deltas)-len(late),
                             f'{method}_median_post_switch_charge': median(late) if late else None})
        entries.append(dict(family=family, law=law, draws=len(cases), **measures,
                            mean_entry_prefix=mean(case['ordinary_entry_prefix'] for case in cases)))
    write_csv(output, entries)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('archives', 'receipts', 'output'):
        parser.add_argument(f'--{name}', required=True, type=Path)
    report(**vars(parser.parse_args()))
