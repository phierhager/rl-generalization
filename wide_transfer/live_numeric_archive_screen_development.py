"""Hold fresh-return screening slots fixed when testing archived credit after recoding."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from importlib import import_module
from itertools import product
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import live_archived_numeric_chart_development as prior


FRESH, ARCHIVE = ARMS = 'live_matched_fresh_numeric_chart', 'live_matched_archive_numeric_chart'
NAMESPACE = 'engineering-live-numeric-archive-screen'
DRAWS = range(2310180, 2310188)


class MatchedArchive(prior.ArchiveAttempt):
    def transport(self, history, allowed, fallback, horizon):
        offers = super().transport(history, allowed, fallback, horizon)
        return offers if offers is not None and offers[0] is not None else None


class MatchedFresh(MatchedArchive):
    def transport(self, history, allowed, fallback, horizon):
        offers = super().transport(history, allowed, fallback, horizon)
        if offers is None:
            return None
        fresh, _ = offers
        return fresh, fresh


def collect(panel, identity, arm, namespace):
    attempt = MatchedArchive if arm == ARCHIVE else MatchedFresh
    with patch.multiple(prior, ArchiveAttempt=attempt, NAMESPACE=namespace):
        return prior.collect(panel, identity, arm)


def evaluate(case):
    module, identity = case
    panel = import_module(module)
    shared, fresh = collect(panel, identity, FRESH, NAMESPACE)
    matched, archive = collect(panel, identity, ARCHIVE, NAMESPACE)
    if shared != matched:
        raise ValueError('hold the edit, protection and score clocks fixed across the screen comparison')
    result = dict(shared, arms={FRESH: fresh, ARCHIVE: archive})
    rows = prior.build.service.trace_receipts(result)
    for row in rows:
        if row['refused']:
            continue
        trace = result['arms'][row['arm']]
        aimed = [event for event in trace['binding_events'] if event.get('transport_offered')]
        selected = {event['start'] for event in aimed if event.get('transport_nominated')}
        draws = [trial for trial in trace['trials'] if trial['start'] in selected and trial['approval']]
        row.update(aligned_screens=len(aimed), shortlisted_archives=len(selected), admitted_archives=len(draws),
                   independent_repair_archives=sum(trial['start'] >= result['switch'] and bool(trial['repair_challenges'])
                                                   for trial in draws),
                   cumulative=trace['cumulative_gain'], exposed=trace['exposed'],
                   assessment_loss=any(score['raw_loss'] for score in trace['scores'].values()))
    return rows


def cases(draws):
    for (family, design), draw in product(prior.costed.FAMILIES.items(), draws):
        yield design.__name__, (family, 'observation', draw)
    panel = prior.costed.prior.disclosed
    for law in panel.regimes(panel.REFUSAL):
        yield panel.__name__, (panel.REFUSAL, law, draws[0])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    roster = cases(DRAWS[:1] if args.smoke else DRAWS)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for group in pool.map(evaluate, roster) for row in group])
