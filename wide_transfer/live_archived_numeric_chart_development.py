"""Compare carried numeric credit and fresh credit under the same live review budget."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import astuple
from importlib import import_module
from itertools import product
from pathlib import Path
from unittest.mock import patch

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import archived_numeric_chart_transport_development as alignment
from wide_transfer import cost_matched_numeric_chart_transport_development as costed
from wide_transfer import live_unpaired_public_chart_development as build


CONTROL, ARCHIVE = ARMS = build.CHART, 'live_archived_numeric_chart'
MODE = 'transported_ordinary_numeric_chart'
NAMESPACE = 'engineering-live-archived-numeric-chart'
DRAWS = range(2310030, 2310038)
ORIGINAL_RULES, ORIGINAL_RESTORE = build.executable, build.restore
live, base = build.live, build.base


def executable(candidate):
    actor = candidate.base
    if not isinstance(actor, alignment.Rebound):
        return ORIGINAL_RULES(candidate)
    payload = (astuple(actor.chart), (actor.numerator, actor.denominator, actor.offset), actor.geometry.fields,
               tuple(actor.geometry.tags), tuple(map(tuple, actor.weights.tolist())), actor.commands)
    return (((live.TAG, MODE, payload), ()),)


def restore(underlying, reference, horizon, rules, *, evidence=False):
    tag, mode, payload = rules[0][0]
    if tag != live.TAG or mode != MODE:
        return ORIGINAL_RESTORE(underlying, reference, horizon, rules, evidence=evidence)
    (modulus, inverse, origin, lower, divider, width, labels), binding, fields, tags, weights, commands = payload
    chart = build.pulse.Chart(modulus, inverse, origin, lower, divider, width, tuple(labels))
    geometry = base.Geometry(tuple(map(tuple, fields)), tags=tuple(tags))
    actor = base.Policy(geometry, np.asarray(weights), tuple(commands), reference.fallback)
    return live.DeadlineController(alignment.Rebound(actor, chart, binding))


class ArchiveAttempt(build.Attempt):
    def __init__(self, lags):
        super().__init__(lags)
        self.source = None
        self.pending_numeric = None

    def admitted(self, learner, candidate, proof, ordinary, floor):
        super().admitted(learner, candidate, proof, ordinary, floor)
        if self.pending_numeric is not None and candidate[2] == self.pending_numeric[0]:
            _, self.source = self.pending_numeric
            self.pending_numeric = None

    def transport(self, history, allowed, fallback, horizon):
        if self.source is None or self.source[1] != tuple(allowed):
            return None
        chart = build.nominate_chart(history, allowed, self.lags)
        if chart is None:
            return None
        archived, _ = self.source
        old = build.pulse.fit_actor(None, archived, allowed, fallback, horizon)
        observed, current = (build.pulse.evidence(tape, allowed) for tape in (archived, history))
        if old is None or observed is None or current is None:
            return None
        echo = alignment.echo_field(old.geometry, *observed, len(allowed))
        if echo is None:
            return None
        bindings = alignment.align(chart, observed, current, echo, len(allowed), costed.ALIGN_LIMIT)
        if not bindings:
            return None
        fresh = build.pulse.fit_actor(chart, history, allowed, fallback, horizon)
        return fresh, alignment.Rebound(old, chart, bindings[0][1:])

    def propose(self, trials, reference, commands, seed):
        previous = build.proposals.propose
        start = len(self.events)
        observed, available = None, False

        def augment(history, allowed, reference_policy, horizon, floor, child_seed):
            nonlocal observed, available
            bank, status = previous(history, allowed, reference_policy, horizon, floor, child_seed)
            observed = tuple(history), tuple(allowed)
            if any(name.startswith('group_') for name in bank) or self.source is None:
                return bank, status
            fallback = reference_policy.fallback
            if base.select_layout(history, allowed, fallback) is not None:
                return bank, status
            alternatives = self.transport(history, allowed, fallback, horizon)
            if alternatives is not None:
                fresh, archive = alternatives
                if fresh is not None:
                    bank['credit'] = live.DeadlineController(fresh)
                bank[base.NAME] = live.DeadlineController(archive)
                available = True
            return bank, status

        self.pending_numeric = None
        with patch.object(build.proposals, 'propose', augment):
            program, route = super().propose(trials, reference, commands, seed)
        encoding = program[0][0][1] if program else None
        if encoding == base.MODE and observed is not None:
            self.pending_numeric = program, observed
        if len(self.events) > start and available:
            event = self.events[-1]
            screened = any(name == base.NAME for name, _ in event['measured'])
            event.update(transport_offered=screened, transport_nominated=encoding == MODE,
                         chart_verified=True, chart_nomination=encoding in (build.MODE, MODE),
                         numeric_screen=screened or any(name == 'credit' for name, _ in event['measured']),
                         numeric_nomination=encoding in (base.MODE, build.MODE, MODE))
        return program, route


def collect(panel, identity, arm):
    if arm == CONTROL:
        return build.collect(panel, identity, CONTROL, NAMESPACE)
    with patch.multiple(build, Attempt=ArchiveAttempt, executable=executable, restore=restore):
        return build.collect(panel, identity, ARCHIVE, NAMESPACE)


def evaluate(case):
    module, identity = case
    panel = import_module(module)
    header, original = collect(panel, identity, CONTROL)
    matched, transported = collect(panel, identity, ARCHIVE)
    if header != matched:
        raise ValueError('the original and archived fit must use the same deployment clocks')
    result = dict(header, arms={CONTROL: original, ARCHIVE: transported})
    rows = build.service.trace_receipts(result)
    for row in rows:
        if row['refused']:
            continue
        trace = result['arms'][row['arm']]
        attempts = [event for event in trace['binding_events'] if event.get('transport_offered')]
        nominees = {event['start'] for event in attempts if event.get('transport_nominated')}
        admitted = [trial for trial in trace['trials'] if trial['start'] in nominees and trial['approval']]
        row.update(archive_offers=len(attempts), archive_nominations=len(nominees), archive_approvals=len(admitted),
                   wholly_fresh_archives=sum(trial['start'] >= result['switch'] and bool(trial['repair_challenges'])
                                            for trial in admitted),
                   cumulative=trace['cumulative_gain'], exposed=trace['exposed'],
                   assessment_loss=any(score['raw_loss'] for score in trace['scores'].values()))
    return rows


def cases(draws):
    for family, panel in costed.FAMILIES.items():
        for law, draw in product(build.LAWS, draws):
            yield panel.__name__, (family, law, draw)
    panel = costed.prior.disclosed
    for law in panel.regimes(panel.REFUSAL):
        yield panel.__name__, (panel.REFUSAL, law, draws[0])


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--workers', type=int, default=4)
    cli.add_argument('--smoke', action='store_true')
    args = cli.parse_args()
    roster = cases(DRAWS[:1] if args.smoke else DRAWS)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for group in pool.map(evaluate, roster) for row in group])
