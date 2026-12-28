"""Test review allocations that identify larger policy edits under joint gain and harm bounds."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import cache, partial
from hashlib import sha256
from importlib import import_module
from itertools import product
from math import log, sqrt
from pathlib import Path

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import irreversible_directional_bank_development as prior
from wide_transfer.study import upper_binomial


DRAWS = range(2310270, 2310294)
BUDGETS = 128, 256, 512, 1024, 2048
CHECKS = 8, 16, 32, 64, 96, 128, 192, 256, 384, 512, 768, 1024
BLOCKS = prior.model.credit.ScheduledCommitments.slots
HARM_LIMIT, PENALTY, PAYOFF_RANGE = .05, .35, 1.35
TAIL = .05/(4*BLOCKS*len(CHECKS))
ARMS = 'independent_switches', 'balanced_counts', 'largest_unresolved_count'
WORLDS = (
    ('additive', (0., 0., 0., 0., 0., 0., 0.)),
    ('full_deviation_fault', (0., 0., 0., 0., 0., 0., .24)),
    ('late_joint_fault', (0., 0., 0., 0., 0., .18, .26)),
    ('near_bound_fault', (0., 0., 0., 0., .025, .04, .04)),
)


@cache
def risk_interval(losses, count):
    return 1.-upper_binomial(count-losses, count, TAIL), upper_binomial(losses, count, TAIL)


class Reviews:
    def __init__(self):
        self.returns = [[] for _ in range(BLOCKS+1)]
        self.losses = [0]*(BLOCKS+1)
        self.bounds = {}
        self.frontier = 0

    def record(self, count, gain, harm):
        if count == 0:
            return
        returns = self.returns[count]
        returns.append(gain)
        self.losses[count] += int(harm)
        n = len(returns)
        if n in CHECKS:
            risk_lower, risk_upper = risk_interval(self.losses[count], n)
            width = sqrt(2.*np.var(returns, ddof=1)*log(2./TAIL)/n) + 7.*PAYOFF_RANGE*log(2./TAIL)/(3.*(n-1))
            center = float(np.mean(returns))
            lower, upper = center-width, center+width
            self.bounds[count] = lower, upper, risk_lower, risk_upper
            if lower > 0. and risk_upper <= HARM_LIMIT:
                self.frontier = max(self.frontier, count)

    def unresolved(self, count):
        bound = self.bounds.get(count)
        exhausted = len(self.returns[count]) >= CHECKS[-1]
        return not exhausted and (bound is None or bound[1] > 0. and bound[2] <= HARM_LIMIT)

    def next_count(self):
        return next((count for count in range(BLOCKS, self.frontier, -1) if self.unresolved(count)), None)


def oracle_contrast(task, law):
    programs = prior.model.credit.PROGRAMS
    table = np.asarray([[task.payouts(profile, law)[program] for program in programs]
                        for profile in range(task.profile_count)])
    bank = prior.model.choose_bank(table)
    return table[:, bank].max(axis=1) - table[:, bank[0]]


def observe_all_counts(contrast, seed):
    count = BUDGETS[-1]
    rng = np.random.default_rng(int.from_bytes(sha256(seed.encode()).digest()[:8], byteorder='big'))
    states = rng.integers(len(contrast), size=(count, BLOCKS))
    grade = rng.uniform(.984, 1., size=(count, BLOCKS))
    effects = grade*contrast[states]/BLOCKS
    # The contexts are independent and identically distributed, so their first k positions
    # have the same law as a uniformly randomized subset of k positions.
    returns = np.column_stack((np.zeros(count), effects.cumsum(axis=1)))
    return returns, rng.random(count), rng.binomial(BLOCKS, .5, size=count)


def one_replication(family, law, draw, arm, world, probabilities, task, contrast, returns, shocks, counts,
                    reviews=Reviews):
    recorded = reviews()
    queries, first = 0, None
    values = np.arange(BLOCKS+1)*.992*contrast.mean()/BLOCKS - PENALTY*np.asarray(probabilities)
    truthful = max((count for count in range(1, BLOCKS+1)
                    if probabilities[count] <= HARM_LIMIT and values[count] > 0.), default=0)
    choices = np.count_nonzero(contrast)/len(contrast)
    rows = []
    for time in range(BUDGETS[-1]):
        if arm == 'independent_switches':
            level = int(counts[time])
        elif arm == 'balanced_counts':
            level = BLOCKS - time % BLOCKS
        else:
            level = recorded.next_count()
        if level is not None:
            harm = shocks[time] < probabilities[level]
            recorded.record(level, returns[time, level] - PENALTY*harm, harm)
            queries += 1
            if first is None and recorded.frontier:
                first = queries
        if time+1 not in BUDGETS:
            continue
        selected = recorded.frontier
        rows.append(dict(family=family, law=law, draw=draw, arm=arm, world=world, budget=time+1, paid_pairs=queries,
                         experience=2*(task.horizon+1)*queries, first_release_pairs=first, selected_count=selected,
                         maximum_safe_count=truthful, displacement=choices*selected/BLOCKS,
                         oracle_displacement=choices*truthful/BLOCKS,
                         gain=float(values[selected]), true_harm=probabilities[selected],
                         harm_gate_violated=probabilities[selected] > HARM_LIMIT,
                         full_reviews=len(recorded.returns[BLOCKS])))
    return rows


def evaluate(case, panels):
    (family, law), draw = case
    task = import_module(panels[family]).TASKS[family]
    seed = f'development-block-displacement-frontier:{family}:{law}:{draw}'
    contrast = oracle_contrast(task, law)
    returns, shocks, counts = observe_all_counts(contrast, seed)
    return [row for (world, probabilities), arm in product(WORLDS, ARMS)
            for row in one_replication(family, law, draw, arm, world, probabilities, task, contrast, returns, shocks, counts)]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    old = prior.model.credit
    conditions = (*old.order.CASES, *prior.ADDITIONAL_CASES)
    panels = {family: old.panel.__name__ for family, _ in old.order.CASES}
    panels.update({family: prior.additional.__name__ for family, _ in prior.ADDITIONAL_CASES})
    roster = product(conditions, DRAWS[:1] if args.smoke else DRAWS)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for batch in pool.map(partial(evaluate, panels=panels), roster) for row in batch])
