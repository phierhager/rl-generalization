"""Test whether a delayed native reading falls outside a released controller's scope."""

import argparse
from csv import DictReader
from itertools import product
from math import log, log1p
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from online_split_audit import lower_mean
from wide_transfer import acquired_readout_roles as readout
from wide_transfer import readout_recovery_external_panel as panel
from wide_transfer.history_repair_study import tuples
from wide_transfer.lease_retention_tasks import DRIVE
from wide_transfer.monitored_composition_transfer import MONITOR_TAIL
from wide_transfer.observable_cycle_archive_diagnostic import source_rows
from wide_transfer.readout_recovery_external_evaluation import ARMS
from wide_transfer.readout_recovery_external_tasks import NativeHumanoidTransfer, humanoid_response
from wide_transfer.scope_monitor_tasks import FAST


SHARDS = 0, 31, 63
ARM, FAMILY = ARMS[-1], panel.NATIVE
POWER = .80


def minimum_return_requests(actual, threshold):
    if actual is None or not actual < threshold < 1.:
        return None
    mixing = (threshold-actual)/(1.-actual)
    information = -log1p(-mixing)
    decision = POWER*log(POWER/MONITOR_TAIL)+(1.-POWER)*log((1.-POWER)/(1.-MONITOR_TAIL))
    return decision/information


def exact_return(rules):
    header, *decisions = tuples(rules)
    if header[0][0] != readout.TAG:
        return None
    (_, timing, roles, _), _ = header
    task = NativeHumanoidTransfer
    if len(roles) != 1 or roles[0][:2] != (task.PROBE, FAST) or any(key[0] != task.COMMIT for key, _ in decisions):
        return None
    _, _, lags, tokens = roles[0]
    table = dict(decisions)
    payouts = []
    for facing, offset, delay in product(range(2), range(-4, 5), range(2, 5)):
        heading = task.HEADING+humanoid_response(facing, offset, True, None, True)[0]
        command, = table.get((task.COMMIT, heading), (None,))
        if delay+1 in lags and (timing or heading in tokens) and command in DRIVE:
            _, shift, height, _ = humanoid_response(facing, offset, True, command, True)
            lift = min(1., max(0., (height-.135)/.035))
            direction = min(1., max(0., (shift-.007)/.022))
            payouts.append(.9905*lift*direction)
        else:
            payouts.append(0.)
    return task.baseline+task.width*mean(payouts)


def examine(row):
    ledger = row['arms'][ARM]
    receipt = ledger['receipt']
    switch, cutoff = row['switch'], row['clocks'][-1]
    releases = [entry for entry in receipt['attempts'] if entry['approved'] and entry['finish'] < switch]
    if not releases:
        return dict(draw=row['draw'], viable=False)
    entry = releases[-1]
    release = entry['finish']
    alarm = next((clock for clock, _ in receipt['alarms'] if clock >= release), None)
    if alarm is not None and alarm < switch:
        return dict(draw=row['draw'], viable=False)
    ordinary = panel.protected.capability(NativeHumanoidTransfer).catalogue.ordinary
    anchor = lower_mean([value for mode, value, _, _ in entry['audit']['entry_evidence'] if mode == ordinary], MONITOR_TAIL)
    checks = {start: mode == ordinary and all(valid for _, valid in evidence)
              for start, _, _, mode, evidence in receipt['reset_receipts']}
    after = [value for start, _, finish, _, value, _ in receipt['monitored']
             if switch <= start and finish <= min(alarm if alarm is not None else cutoff, cutoff) and checks[start]]
    expected = exact_return(entry['rules'])
    lags = tuple(entry['rules'][0][0][2][0][2]) if expected is not None else ()
    active = ledger['scores']['final']['active']
    return dict(draw=row['draw'], viable=True, alarm=alarm, active=active,
                anchor=anchor, checked_lags=lags, exact_edited_return=expected,
                marginal_null_holds=expected is not None and expected >= anchor,
                mean_test_requests_for_80_power=minimum_return_requests(expected, anchor),
                observed_changed_mean=mean(after) if after else None, ordinary_after=len(after))


def report(archives, receipts, output):
    with receipts.open(newline='', encoding='utf-8') as stream:
        index = {int(row['shard']): row for row in DictReader(stream)
                 if row['family'] == FAMILY and row['engineering'] == 'False'}
    signature = panel.lock()
    draws = [examine(row) for shard in SHARDS
             for row in source_rows(archives, index[shard], shard, signature, registration=panel, family=FAMILY)
             if row['regime'] == 'dynamics']
    if len({row['draw'] for row in draws}) != 48:
        raise ValueError('the timing diagnosis needs every independently prespecified draw')
    write_csv(output, draws)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('--archives', '--receipts', '--output'):
        parser.add_argument(name, required=True, type=Path)
    args = parser.parse_args()
    report(args.archives, args.receipts, args.output)
