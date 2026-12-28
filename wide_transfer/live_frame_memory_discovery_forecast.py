"""Check two scout-based forecasts on verified later-selected frame cohorts."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import approval_freshness_attribution as freshness
from wide_transfer import checked_frame_memory as memory
from wide_transfer import live_frame_memory_external as design
from wide_transfer.frame_memory_query_timing import search_profile
from wide_transfer.panel import REGIMES


def roster(directory):
    seen = Counter()
    for row in freshness.verified_rows(design, directory):
        family, law, draw = row['family'], row['law'], row['draw']
        if law not in REGIMES:
            continue
        shard = (draw-design.DRAWS[0]) % design.SHARDS
        primary = row['arms'][design.study.PRIMARY]
        epochs = ('initial', 'repair')
        for epoch in epochs:
            key = family, law, shard, epoch
            if seen[key] >= 2:
                continue
            candidates = [event for event in primary['binding_events'] if event.get('framed')
                          and (event['start'] >= row['switch']) == (epoch == 'repair')]
            if candidates:
                seen[key] += 1
                yield row, candidates[0]['start'], shard, epoch


def replay(item):
    row, target, shard, epoch = item
    identity = row['family'], row['law'], row['draw']
    arm = design.study.PRIMARY
    observed, predictions = [], []
    learner = design.study.learner
    supplement, query, observe = learner.Attempt.supplement, memory.Search.query, memory.Search.observe
    enabled = False

    def capture_fit(instance, trials, reference, commands, repeat, first, structure, count, seed):
        nonlocal enabled
        enabled = trials.world.spent - sum(len(words) for words, _, _ in first) == target
        try:
            return supplement(instance, trials, reference, commands, repeat, first, structure, count, seed)
        finally:
            enabled = False

    def capture_query(search):
        if enabled and not predictions:
            predictions.append(search_profile(search))
        return query(search)

    def capture_payoff(search, history, program=None):
        if enabled and program is not None:
            observed.append(history[2])
        return observe(search, history, program)

    with (patch.object(learner.Attempt, 'supplement', capture_fit), patch.object(memory.Search, 'query', capture_query),
          patch.object(memory.Search, 'observe', capture_payoff)):
        header, trace = learner.collect(design, identity, arm, design.study.NAMESPACE)
    expected = {key:value for key,value in row.items() if key != 'arms'}
    if json.loads(json.dumps(header)) != expected or json.loads(json.dumps(trace)) != row['arms'][arm]:
        raise ValueError('forecast attribution must preserve the exact signed matched history')
    event = next(fit for fit in trace['binding_events'] if fit['start'] == target)
    if len(predictions) != 1 or len(observed) != event['framed_queries']:
        raise ValueError('capture the chosen fitting cohort with all executed structured queries')
    floor = design.FAMILIES[identity[0]].baseline
    width = design.ceiling(*identity[:2])-floor
    payouts = [(raw-floor)/width for raw in observed]
    wire = (json.dumps(row,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()
    return dict(family=identity[0], law=identity[1], draw=identity[2], arm=arm, epoch=epoch, shard=shard,
                first_near_ceiling=next((i for i,payout in enumerate(payouts,1) if payout >= .98), None),
                best_8=max(payouts[:8]), best=max(payouts), queries=len(payouts), source_sha256=sha256(wire).hexdigest(),
                **predictions[0])


def summarize(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row['family'],row['epoch']].append(row)
    for (family, epoch), draws in sorted(grouped.items()):
        for budget in (1,8):
            events = [row['first_near_ceiling'] is not None and row['first_near_ceiling'] <= budget for row in draws]
            for score, field in (('bank_size','programs'),('scout_tied_best','joint_best_candidates')):
                prediction = [min(1,budget/row[field]) for row in draws]
                yield dict(family=family, epoch=epoch, budget=budget, predictor=score, draws=len(draws),
                           found=sum(events), observed=mean(events), forecast=mean(prediction),
                           brier=mean((p-y)**2 for p,y in zip(prediction,events,strict=True)))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--verified-report', type=Path, required=True)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--workers', type=int, default=5)
    args = cli.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(replay, roster(args.verified_report)))
    write_csv(args.output/'framed-forecast-replays.csv', rows)
    write_csv(args.output/'framed-forecast-cells.csv', list(summarize(rows)))
