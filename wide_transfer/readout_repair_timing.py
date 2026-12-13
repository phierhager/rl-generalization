"""Attribute repair charges on the original prespecified readout replay shards."""

import argparse
from collections import defaultdict
from csv import DictReader
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer.acquired_readout_roles import TAG
from wide_transfer import timed_readout_external_panel as study
from wide_transfer.observable_cycle_archive_diagnostic import source_rows
from wide_transfer.recurrent_context_transfer_evaluation import EARLY_WINDOW
from wide_transfer.timed_readout_external_evaluation import ARMS


SHARDS = 0, 31, 63
STAGES = ('detect', 'between_attempts', 'failed_attempts', 'discovery', 'fit', 'pressure_screen', 'entry_audit')


def compare_roles(before, after):
    programs = before['rules'][0][0], after['rules'][0][0]
    if any(program[0] != TAG for program in programs):
        return {}
    first, second = ({cue: (command, tuple(lags), tuple(tokens)) for cue, command, lags, tokens in program[2]}
                     for program in programs)
    prior = {cue: fields[0] for cue, fields in first.items()}
    current = {cue: fields[0] for cue, fields in second.items()}
    return dict(same_producer_commands=prior == current,
                same_delays=prior == current and all(first[cue][1] == second[cue][1] for cue in first),
                same_surveyed_tokens=prior == current and all(first[cue][2] == second[cue][2] for cue in first))


def measured(row):
    cutoff, change = row['clocks'][-1], row['switch']
    for arm in ARMS:
        receipt = row['arms'][arm]['receipt']
        attempts = [attempt for attempt in receipt['attempts'] if attempt['finish'] <= cutoff]
        opened = next((attempt for attempt in reversed(attempts) if attempt['approved'] and attempt['finish'] < change), None)
        later = next((attempt for attempt in attempts if attempt['approved'] and attempt['start'] >= change), None)
        alarms = [time for time, _ in receipt['alarms'] if change <= time <= cutoff]
        alarm = min(alarms, default=None)
        record = dict(family=row['family'], law=row['regime'], draw=row['draw'], arm=arm, observed=bool(later),
                      incumbent_at_edit=bool(opened and not any(opened['finish'] <= time < change for time, _ in receipt['alarms'])))
        if record['incumbent_at_edit'] and later is not None and alarm is not None and alarm <= later['start']:
            failed = sum(attempt['finish']-attempt['start'] for attempt in attempts
                         if alarm <= attempt['start'] < later['start'])
            fitting, audit = later['fitted'], later['audit']
            charges = dict(detect=alarm-change, between_attempts=later['start']-alarm-failed, failed_attempts=failed,
                           discovery=fitting['global_charge'], fit=fitting['fit_charge'], pressure_screen=fitting['scope_charge'],
                           entry_audit=audit['finish']-audit['start'])
            delay = later['finish']-change
            if min(charges.values()) < 0 or sum(charges.values()) != delay:
                raise ValueError('the elapsed repair charges must add up to the signed release delay')
            remaining = delay-charges['detect']
            record.update(charges, delay=delay, timely=delay < EARLY_WINDOW, remaining=remaining,
                          timely_without_detection=remaining < EARLY_WINDOW)
            record.update(compare_roles(opened, later))
        yield record


def summarize(records):
    groups = defaultdict(list)
    for record in records:
        groups[record['family'], record['law'], record['arm']].append(record)
    result = []
    for (family, law, arm), rows in sorted(groups.items()):
        if len(rows) != 48 or len({row['draw'] for row in rows}) != len(rows):
            raise ValueError('every nominated comparison needs all draws in its three prespecified shards')
        timed = [row for row in rows if 'delay' in row]
        matched = [row for row in timed if 'same_producer_commands' in row]
        result.append(dict(family=family, law=law, arm=arm, draws=len(rows), incumbent_at_edit=sum(r['incumbent_at_edit'] for r in rows),
                           post_edit_releases=sum(r['observed'] for r in rows), timed_releases=len(timed),
                           timely=sum(row['timely'] for row in timed),
                           timely_without_detection=sum(row['timely_without_detection'] for row in timed),
                           minimum_remaining=min((row['remaining'] for row in timed), default=None),
                           matched_readout_programs=len(matched),
                           **{name: sum(row[name] for row in matched)
                              for name in ('same_producer_commands', 'same_delays', 'same_surveyed_tokens')},
                           **{f'mean_{stage}': mean(row[stage] for row in timed) if timed else None for stage in (*STAGES, 'delay')}))
    return result


def report(archives, receipts, output):
    with receipts.open(newline='', encoding='utf-8') as stream:
        records = {(row['family'], int(row['shard'])): row for row in DictReader(stream) if row['engineering']=='False'}
    seal = study.lock()
    rows = (summary for family in study.NOMINATIONS for shard in SHARDS
            for row in source_rows(archives, records[family, shard], shard, seal, registration=study, family=family)
            if row['regime'] == study.NOMINATIONS[family] for summary in measured(row))
    write_csv(output, summarize(rows))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('--archives', '--receipts', '--output'):
        parser.add_argument(name, required=True, type=Path)
    args = parser.parse_args()
    report(args.archives, args.receipts, args.output)
