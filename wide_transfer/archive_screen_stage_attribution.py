"""Trace where archive transfer stops while verifying unchanged frozen decisions."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from functools import partial
import json
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import read_json, write_csv
from wide_transfer import approval_freshness_attribution
from wide_transfer import live_numeric_archive_screen_external as design
from wide_transfer import live_numeric_archive_screen_runner as runner


comparison = runner.learners
method = comparison.prior


class AuditedAttempt(comparison.MatchedArchive):
    def __init__(self, lags, records):
        super().__init__(lags)
        self.records, self.observed = records, None

    def observe_result(self, function, field, predicate=bool):
        def call(*args, **kwargs):
            result = function(*args, **kwargs)
            self.observed[field] = predicate(result)
            return result

        return call

    def transport(self, history, allowed, fallback, horizon):
        self.observed['alignment_attempted'] = True

        def observe_fit(chart, *args, **kwargs):
            result = actor_fit(chart, *args, **kwargs)
            renamed = 'current_fit_available' if chart is not None else 'archived_fit_available'
            self.observed[renamed] = result is not None
            return result

        actor_fit = method.build.pulse.fit_actor
        calls = ((method.build, 'nominate_chart', 'current_chart_checked', lambda result: result is not None),
                 (method.alignment, 'echo_field', 'old_reply_field_available', lambda result: result is not None),
                 (method.alignment, 'align', 'archive_aligned', bool))
        with ExitStack() as hooks:
            for module, name, field, predicate in calls:
                original = getattr(module, name)
                hooks.enter_context(patch.object(module, name, self.observe_result(original, field, predicate)))
            hooks.enter_context(patch.object(method.build.pulse, 'fit_actor', observe_fit))
            return super().transport(history, allowed, fallback, horizon)

    def propose(self, trials, reference, commands, seed):
        before = len(self.events)
        self.observed = dict(start=trials.world.spent, archived_fit_at_entry=self.source is not None)
        proposals = method.build.proposals
        ordinary, layout = proposals.propose, method.base.select_layout

        def bank(history, allowed, policy, horizon, floor, child_seed):
            result, status = ordinary(history, allowed, policy, horizon, floor, child_seed)
            self.observed.update(fit_available=True, structured_offer=any(key.startswith('group_') for key in result),
                                 archive_command_scope_matches=self.source is not None and self.source[1] == tuple(allowed))
            return result, status

        inspect_layout = self.observe_result(layout, 'ordinary_numeric_layout', lambda result: result is not None)
        with patch.object(proposals, 'propose', bank), patch.object(method.base, 'select_layout', inspect_layout):
            program, reason = super().propose(trials, reference, commands, seed)
        self.observed.update(screen_completed=len(self.events) > before, nomination_result=reason)
        if len(self.events) > before:
            event = self.events[-1]
            self.observed.update(archive_screened=bool(event.get('transport_offered')),
                                 archive_selected=bool(event.get('transport_nominated')))
        self.records.append(self.observed)
        return program, reason


def replay(expected):
    identity = expected['family'], expected['law'], expected['draw']
    details = []
    with patch.object(comparison, 'MatchedArchive', partial(AuditedAttempt, records=details)):
        header, trace = comparison.collect(design, identity, runner.PRIMARY, runner.NAMESPACE)
    canonical = partial(json.dumps, sort_keys=True, separators=(',', ':'), allow_nan=False)
    if canonical(trace) != canonical(expected['arms'][runner.PRIMARY]):
        raise ValueError(f'attribution changed the signed archive history for {identity}')
    if canonical(header) != canonical({name: expected[name] for name in header}):
        raise ValueError('attribution changed a registered assessment clock or scope')
    approvals = {trial['start']: trial for trial in trace['trials'] if trial['approval']}
    for row in details:
        admitted = approvals.get(row['start'])
        yield dict(family=identity[0], law=identity[1], draw=identity[2], edit=header['switch'],
                   archive_approved=bool(admitted and row.get('archive_selected')),
                   archive_checked_approval=bool(admitted and row.get('archive_selected')
                                                 and row['start'] >= header['switch'] and admitted['repair_challenges']),
                   **row)


def measured(expected):
    return list(replay(expected))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    sources = parser.add_mutually_exclusive_group(required=True)
    sources.add_argument('--verified-report', type=Path)
    sources.add_argument('--reserved-engineering', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    if args.reserved_engineering:
        sample = [row for row in read_json(args.reserved_engineering) if row['law'] == 'observation']
        if len(sample) != len(design.NOMINATIONS) or any(row['draw'] != runner.ENGINEERING for row in sample):
            raise ValueError('the engineering input must cover every reserved observation case')
    else:
        selected = {runner.DRAWS[0], runner.DRAWS[-1]}
        sample = [row for row in approval_freshness_attribution.verified_rows(design, args.verified_report)
                  if row['draw'] in selected]
        if len(sample) != 56:
            raise ValueError('require the first and last scientific histories in each protected law')
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for group in pool.map(measured, sample) for row in group])
