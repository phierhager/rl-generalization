"""Require a fresh-fit comparison before proposing any reused observation policy."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from confirmatory.study import write_csv
from wide_transfer import observation_payoff_binding_live_development as live


FRESH, PREVIOUS, PROFILE, PAYOFF = ARMS = live.FRESH, live.PAYOFF, 'profile_against_refit', 'payoff_against_refit'
NAMESPACE = 'disclosed-live-observation-transport-against-fresh-fit'


class FreshChallenge(live.Attempt):
    def screening_pair(self, incumbent, planned):
        if 'complete' in planned:
            return 'fresh', 'complete'
        return 'fresh', incumbent if incumbent != 'fresh' else None


def collect(design, identity, arm):
    proposal = {PROFILE: live.PROFILE, PAYOFF: live.PAYOFF}.get(arm)
    return live.collect(design, identity, arm, method=FreshChallenge(proposal) if proposal else None, namespace=NAMESPACE)


def evaluate(case):
    return live.evaluate(case, arms=ARMS, collector=collect)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--first-draw', type=int, required=True)
    parser.add_argument('--draws', type=int, default=12)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for group in pool.map(evaluate, live.cases(args.first_draw, args.draws)) for row in group])
