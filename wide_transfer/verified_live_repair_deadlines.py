"""Separate scheduling delay from the observed cost of high-gain live repair."""

import argparse
from collections import defaultdict
from importlib import import_module
from pathlib import Path
from statistics import median

from confirmatory.study import write_csv
from wide_transfer.approval_freshness_attribution import stages, verified_rows


PANELS = (
    ('live-replicated', 'live_replicated_scope_transfer_external', ()),
    ('live-action-history-external', 'live_action_history_scope_transfer_external', ('native_blackjack_clipped_risk_control',)),
    ('live-checked-state-external', 'live_checked_state_scope_transfer_external', ()),
    ('live-inventory-external', 'live_inventory_scope_transfer_external', ()),
    ('casting-conflict-development', 'casting_objective_conflict_development', ()),
)


def outcomes(design, directory, replicates):
    groups = defaultdict(list)
    arm = getattr(design.study, 'PRIMARY', getattr(design, 'PRIMARY', None))
    for row in verified_rows(design, directory):
        family, law = row['family'], row['law']
        if family in replicates or law not in ('dynamics', 'objective', 'observation', 'actions'):
            continue
        trace = row['arms'][arm]
        score = trace['scores']
        base = dict(early=score['early']['gain'], late=score['final']['gain'], active=score['final']['active'])
        if base['late'] >= .80:
            floor = design.FAMILIES[family].baseline
            kind = stages(row, trace, floor, 'final')
            if not base['active']:
                raise ValueError('a high final gain requires a live policy at the assessment clock')
            trial = max((record for record in trace['trials']
                         if record['approval'] and record['finish'] <= row['clocks']['final']),
                        key=lambda record: record['finish'])
            base.update(kind=kind)
            if kind == 'fresh_approval' and trial['repair_challenges']:
                fit, audit = trial['fit_charge'], trial['audit_charge']
                duration = trial['finish'] - trial['start']
                early_window = row['clocks']['early'] - row['switch']
                wait = trial['start'] - row['switch']
                if min(wait, fit, audit) < 0 or duration != fit + audit:
                    raise ValueError('the fresh approval ledger must separate billed fitting and audit charges')
                base.update(fresh=True, window=early_window, wait=wait, fit=fit, audit=audit, duration=duration,
                            actual_ready=wait + duration <= early_window, span=design.FAMILIES[family].horizon + 1)
        groups[family, law].append(base)
    return groups


def fields(records):
    late_high = [row for row in records if row['late'] >= .80]
    early_miss = [row for row in late_high if row['early'] < .80]
    fresh = [row for row in early_miss if row.get('fresh')]
    unfinished = [row for row in fresh if not row['actual_ready']]
    fits_without_wait = [row for row in unfinished if row['duration'] <= row['window']]
    time_parts = {f'median_{name}': median(row[name] for row in unfinished) if unfinished else None
                  for name in ('window', 'wait', 'fit', 'audit', 'duration')}
    sensitivity = {f'ready_after_cut_{resets}_reset_lengths': sum(
        row['wait'] + row['duration'] - min(row['audit'], resets * row['span']) <= row['window'] for row in unfinished)
                   for resets in (6, 12)}
    sensitivity['ready_if_no_wait_and_six_shorter'] = sum(
        row['duration'] - min(row['audit'], 6 * row['span']) <= row['window'] for row in unfinished)
    return dict(histories=len(records), early_high=sum(row['early'] >= .80 for row in records), late_high=len(late_high),
                early_miss_late_high=len(early_miss), fresh_checked_early_miss=len(fresh),
                ready_early_below_target=len(fresh) - len(unfinished),
                ready_if_no_wait=len(fits_without_wait), too_slow_even_without_wait=len(unfinished) - len(fits_without_wait),
                retained_or_other=len(early_miss) - len(fresh), **time_parts, **sensitivity)


def summarize(workspace):
    for folder, module, replicates in PANELS:
        design = import_module(f'wide_transfer.{module}')
        paths = workspace / f'.rl-research-{folder}' / 'verified'
        grouped = outcomes(design, paths, replicates)
        for (family, law), histories in sorted(grouped.items()):
            yield dict(study=design.BASE, family=family, law=law, **fields(histories))
        yield dict(study=design.BASE, family='', law='', **fields([row for history in grouped.values() for row in history]))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    write_csv(args.output, list(summarize(args.workspace)))
