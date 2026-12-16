"""Replay finite log support on final policies from the signed pressure experiment."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import approval_freshness_attribution as verified
from wide_transfer import live_numeric_transition_pressure_development as pressure
from wide_transfer import live_numeric_transition_pressure_external as design
from wide_transfer import live_ordinary_readout_credit_development as learner
from wide_transfer import live_ordinary_readout_credit_support as original


def context(arm):
    study = SimpleNamespace(PRIMARY=arm, learner=learner)
    return SimpleNamespace(study=study, FAMILIES=design.FAMILIES, ceiling=design.ceiling)


def samples(directory, arms):
    counts = Counter()
    for row in verified.verified_rows(design, directory):
        family, law, draw = (row[key] for key in ('family', 'law', 'draw'))
        if design.NOMINATIONS.get(family) != law:
            continue
        shard = (draw - design.DRAWS[0]) % design.SHARDS
        for arm in arms:
            approved = original.active_numeric(row, context(arm).study)
            if approved is None:
                continue
            cohort = 'fresh' if approved['start'] >= row['switch'] else 'carried'
            label = family, shard, arm, cohort
            if counts[label] < 2:
                counts[label] += 1
                yield arm, (row, shard, cohort)


def replay(case):
    arm, item = case
    original_collect = learner.collect

    def collect(_panel, identity, _arm, namespace):
        with patch.object(learner, 'collect', original_collect):
            if arm == pressure.CONTROL:
                return original_collect(design, identity, learner.FACTORED, namespace)
            scheduled = pressure.schedule_review if arm == pressure.SCHEDULED else None
            return pressure.collect(design, identity, namespace, scheduled)

    with patch.object(learner, 'collect', collect):
        row = original.replay(item, panel=context(arm), namespace=design.study.NAMESPACE)
    return dict(row, arm=arm)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--verified-report', type=Path, required=True)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--workers', type=int, default=4)
    cli.add_argument('--arm', action='append', choices=design.study.ARMS)
    args = cli.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, list(pool.map(replay, samples(args.verified_report, args.arm or (design.study.PRIMARY,)))))
