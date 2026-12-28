"""Attribute archive-gate outcomes in a signed purposive sample of objective repairs."""

import argparse
import gzip
import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from csv import DictReader
from hashlib import sha256
from math import log
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import file_hash, write_csv
from wide_transfer import delayed_motion_live_study as study
from wide_transfer import clock_context_motion_service as clock
from wide_transfer import delayed_motion_live_service as service
from wide_transfer import delayed_motion_witness as lagged
from wide_transfer import randomized_motion_witness as pulse
from wide_transfer.verify_randomized_motion_transfer_replays import compare

BASE_REFRESH, BASE_RECHECK, BASE_EVALUATE = clock.refresh, service.forecast_matches, lagged.evaluate_lag
BASE_COLLECT = study.collect_lagged


def window_counts(actions, period, lag):
    def fits(start):
        return start + lag <= actions and start % period + lag < period

    randomized = sum(fits(block + slot) for block in range(0, actions, lagged.BLOCK) for slot in (0, 1)) / 2
    count, available = 0, 0
    for start in range(actions):
        if start >= available and fits(start):
            count += 1
            available = start + lag
    return randomized, count


def sample(source):
    by_group = defaultdict(list)
    path = study.fixed.prior.ROOT / 'wide_transfer/delayed-motion-live-signed-sources.csv'
    with path.open(newline='') as receipts:
        expected = {f"{row['family']}-{row['law']}-{row['shard']}.jsonl.gz": row['sha256']
                    for row in DictReader(receipts) if row['law'] == 'objective'}
    if len(expected) != 8:
        raise ValueError('need the eight authenticated objective-edit payload hashes')
    for name, digest in sorted(expected.items()):
        shard = source / name
        if file_hash(shard) != digest:
            raise ValueError(f'the objective source {name} differs from its signed receipt')
        with gzip.open(shard, 'rb') as records:
            for line in records:
                row = json.loads(line)
                trials = row['arms'][study.PRIMARY]['trials']
                first = next((trial for trial in trials if trial['clock_motion_approval']
                              and row['switch'] <= trial['start'] and trial['finish'] <= row['clocks']['final']), None)
                group = first['clock_motion_status'] if first else 'no_recertification'
                by_group[row['family'], group].append((row['draw'], line))
    for (_, group), items in sorted(by_group.items()):
        for _, line in sorted(items)[:12]:
            yield group, line


def replay(item):
    group, line = item
    row = json.loads(line)
    identity = row['family'], row['law'], row['draw']
    checks = []

    def refresh(trials, reference, seed, archive, measurements):
        details = dict(family=identity[0], draw=identity[2], cohort=group, arrival=trials.world.spent,
                       source_sha256=sha256(line).hexdigest())
        prior_model = clock.coded.restore(reference, trials.span - 1, archive[0], evidence=True).base
        stats, forecast_calls = [], []

        def capture(*args):
            result = BASE_EVALUATE(*args)
            stats.append(result)
            return result

        def forecast(*args):
            with patch.object(lagged, 'evaluate_lag', capture):
                decision = BASE_RECHECK(*args)
            forecast_calls.append(decision)
            return decision

        with patch.object(clock, 'forecast_matches', forecast):
            result = BASE_REFRESH(trials, reference, seed, archive, measurements)
        if stats:
            witness = stats[0]
            contexts = witness['contexts']
            details.update(contexts=len(contexts),min_command_count=min(min(c['counts']) for c in contexts),
                           min_evidence=min(c['log_evidence'] for c in contexts),
                           low_count=sum(min(c['counts']) < pulse.MIN_PER_COMMAND for c in contexts),
                           low_evidence=sum(c['log_evidence'] < log(prior_model.role.contexts / pulse.WITNESS_ALPHA)
                                            for c in contexts),
                           calibration_mismatch=sum(c['calibration'] is None or not
                                                    pulse.CALIBRATION[0] <= c['calibration'] <= pulse.CALIBRATION[1] for c in contexts),
                           placebo=witness['placebo'])
        details.update(accepted=bool(result), called_forecast=bool(forecast_calls),
                       passed_forecast=bool(forecast_calls and forecast_calls[0]))
        checks.append(details)
        return result

    def collect(arm, *args, **kwargs):
        if arm != study.PRIMARY:
            return BASE_COLLECT(arm, *args, **kwargs)
        with patch.object(clock, 'refresh', refresh):
            return BASE_COLLECT(arm, *args, **kwargs)

    with patch.object(study, 'collect_lagged', collect):
        observed = study.case(identity)
    compare(json.loads(json.dumps(observed, allow_nan=False)), row)
    return checks or [dict(family=identity[0], draw=identity[2], cohort=group, accepted=False, called_forecast=False,
                           arrival=None, source_sha256=sha256(line).hexdigest())]


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('source', type=Path)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--workers', type=int, default=6)
    args = cli.parse_args()
    inputs = list(sample(args.source))
    print(f'Replaying {len(inputs)} signed objective-edit histories for archive diagnostics.', flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as workers:
        rows = [line for result in workers.map(replay, inputs) for line in result]
    write_csv(args.output, rows)
    groups = defaultdict(Counter)
    for row in rows:
        metric = groups[row['family'], row['cohort']]
        metric['checks'] += 1
        for key in ('accepted', 'called_forecast', 'passed_forecast', 'low_count', 'low_evidence', 'calibration_mismatch'):
            metric[key] += bool(row.get(key))
    for label, numbers in sorted(groups.items()):
        print(label, dict(numbers))
    for period, lag in ((22, 4), (19, 2)):
        print(period, lag, window_counts(132, period, lag))
