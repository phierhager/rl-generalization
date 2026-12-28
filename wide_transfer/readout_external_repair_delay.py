"""Attribute renewal delay to detection, protected fitting, and entry checks."""

import argparse
from collections import Counter
from csv import DictReader
from math import log
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from online_split_audit import log_evidence
from wide_transfer import readout_role_repair as repair
from wide_transfer import repeated_readout_evidence as repeated
from wide_transfer import repeated_readout_external_panel as panel
from wide_transfer.guarded_transfer import OPERATIONAL
from wide_transfer.observable_cycle_archive_diagnostic import source_rows
from wide_transfer.recurrent_context_transfer_evaluation import EARLY_WINDOW
from wide_transfer.recurrent_option_online import TAIL


SHARDS = 0, 31, 63
ARM = 'recurring_cues_accumulated'


def optimistic_early(incumbent, delay):
    """Give the incumbent all time before release and the oracle the remainder."""
    stale_share = min(delay, EARLY_WINDOW)/EARLY_WINDOW
    return stale_share*incumbent+(1-stale_share)*OPERATIONAL


def first_positive_charge(evidence, floor, ordinary):
    """Replay the existing gain test at each prefix of ordinary admission."""
    observed, charge = [], 0
    for mode, raw, used, verified in evidence:
        if not verified or raw < floor:
            raise ValueError('a stopped admission cannot support the positive-gain comparison')
        charge += used
        if mode == ordinary:
            observed.append(raw)
            if (raw > 0. if floor == 0. else log_evidence(observed, floor) > -log(TAIL)):
                return len(observed), charge
    raise ValueError('the admitted controller must cross the frozen positive-gain threshold')


def explain(row):
    switch = row['switch']
    receipt = row['arms'][ARM]['receipt']
    incumbent = next(entry for entry in reversed(receipt['attempts']) if entry['approved'] and entry['finish'] < switch)
    renewal = next(entry for entry in receipt['attempts'] if entry['approved'] and entry['start'] >= switch)
    alarm = next(clock for clock, _ in receipt['alarms'] if switch <= clock <= renewal['start'])
    fit = renewal['fitted']
    if not fit['warm_attempted']:
        raise ValueError('the inspected renewal must test the archived readouts')
    roles, = repeated.archived_roles(incumbent['rules'])
    calibration = [role.cue for role in roles].index(panel.TASKS[row['family']].anchor)
    complete, = fit['warm_full_resets']
    omissions = fit['warm_omissions']
    assessed = row['arms'][ARM]['scores']['final']['incumbent']
    floor = row['baseline']['value']
    gain = assessed['operation']*(assessed['value']-floor)/(row['ceiling']-floor)
    wait, entry = alarm-switch, renewal['finish']-renewal['audit']['start']
    ordinary = panel.protected.capability(panel.TASKS[row['family']]).catalogue.ordinary
    positive_resets, positive_charge = first_positive_charge(renewal['audit']['entry_evidence'], floor, ordinary)
    return dict(all_full=min(complete) == repair.CHECK_RESETS, warm_validated=fit['warm_validated'],
                calibration_hit=omissions[calibration] > 0, report_hit=omissions[1-calibration] > 0,
                alarm=wait, released=renewal['finish']-switch, repair=renewal['finish']-alarm,
                entry=entry, warm_check=fit['warm_revalidation_charge'], stale_offered_gain=gain,
                instantaneous_oracle_after_alarm=optimistic_early(gain, wait),
                oracle_after_fixed_entry=optimistic_early(gain, wait+entry),
                first_positive_resets=positive_resets, first_positive_charge=positive_charge,
                oracle_after_first_positive=optimistic_early(gain, wait+positive_charge))


def report(archives, receipts, output):
    with receipts.open(newline='', encoding='utf-8') as stream:
        sources = {(row['family'], int(row['shard'])): row for row in DictReader(stream) if row['engineering'] == 'False'}
    seal = panel.lock()
    summary = []
    for family, law in panel.NOMINATIONS.items():
        examples = {}
        for shard in SHARDS:
            for row in source_rows(archives, sources[family, shard], shard, seal, family=family, registration=panel):
                if row['regime'] == law:
                    examples[row['draw']] = explain(row)
        if len(examples) != 48:
            raise ValueError('the diagnostic requires all 48 prespecified nomination draws per family')
        records = list(examples.values())
        counts = Counter((item['calibration_hit'], item['report_hit']) for item in records)
        summary.append(dict(family=family, law=law, draws=len(records),
                            complete_layouts=sum(row['all_full'] for row in records),
                            warm_validations=sum(row['warm_validated'] for row in records),
                            calibration_only_hits=counts[True, False], report_only_hits=counts[False, True],
                            both_hits=counts[True, True], clean_absences=counts[False, False],
                            **{f'mean_{name}_charge': mean(row[name] for row in records)
                               for name in ('alarm', 'released', 'repair', 'entry', 'warm_check')},
                            **{name: mean(row[name] for row in records) for name in ('stale_offered_gain',
                               'instantaneous_oracle_after_alarm', 'oracle_after_fixed_entry',
                               'first_positive_resets', 'first_positive_charge', 'oracle_after_first_positive')}))
    write_csv(output, summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('--archives', '--receipts', '--output'):
        parser.add_argument(name, required=True, type=Path)
    report(**vars(parser.parse_args()))
