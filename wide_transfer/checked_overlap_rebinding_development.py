"""Check whether archived reply roles survive a new observation convention."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from itertools import permutations, product
from pathlib import Path
from random import Random
from statistics import mean
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import aggregate_fragment_credit as fragments
from wide_transfer import checked_overlap_live_development as live
from wide_transfer import checked_overlap_service as service


EXACT_REUSE = service.reuse_goal


def remap(choice, matching, flips):
    original = choice - 1
    bits = tuple(((original >> (1 + index)) & 1) ^ flips[matching[index]] for index in (0, 1))
    orientation = sum(bit << (1 + matching[index]) for index, bit in enumerate(bits))
    return 1 + (orientation | matching[original & 1])


def possible_bindings(cues, requested):
    cohorts = tuple(permutations(cues))
    unique = set()
    for matching, ordering, flips in product(((0, 1), (1, 0)), cohorts, product((0, 1), repeat=2)):
        binding = tuple(sorted((cue, (0, remap(choice, matching, flips)) if model is not None else fragments.REFERENCE)
                               for cue, (_, (model, choice)) in zip(ordering, requested, strict=True)))
        if binding not in unique:
            unique.add(binding)
            yield binding


def reuse_goal(trials, reference, plan, count, drives, responses, archive):
    boundary, _, earlier_replies, binding, earlier_count = archive[0][0][2]
    if earlier_count != count:
        return ()
    if set(plan.cues) == set(boundary[0]) and set(responses) == set(earlier_replies):
        return EXACT_REUSE(trials, reference, plan, count, drives, responses, archive)
    if len(plan.cues) != 2 or len(boundary[0]) != 2:
        return ()
    target = trials.floor + .80 * (1. - trials.floor)
    for current in possible_bindings(plan.cues, tuple(sorted(binding))):
        if trials.available() < 6 or not trials.clean:
            return ()
        rules = service.program(plan, drives, responses, current, count)
        actor = service.restore(reference, trials.span - 1, rules, evidence=True)
        start = trials.sample(actor, 'reply_relabel_first')
        if start is None or start[1] < target:
            continue
        follow = trials.gather(actor, 5, 'reply_relabel_verified')
        if len(follow) == 5 and mean((start[1], *(value for _, value in follow))) >= target:
            return rules
    return ()


def case(identity):
    law, draw = identity
    family = live.design.tasks.OVERLAP
    seed = f'disclosed-reply-archive-relabeling:{family}:{draw}'
    clocks = live.evaluator.live
    random = Random(f'{seed}:clocks')
    switch = random.randint(*clocks.EDIT)
    times = dict(early=switch + random.randint(*clocks.EARLY), sampled=switch + random.randint(*clocks.LATE),
                 final=switch + clocks.WIDTH)
    width = live.design.ceiling(family, law) - live.design.FAMILIES[family].baseline
    results = []
    for transform in (False, True):
        setting = patch.object(service, 'reuse_goal', reuse_goal) if transform else nullcontext()
        with setting:
            history = live.collect(family, law, switch, seed, service, True)
        with patch.object(live.scoring, 'restore', service.restore):
            actual = live.evaluator.summarize(live.design, family, law, seed, history, switch, times, width)
        results.append(dict(law=law, draw=draw, transform=transform, switch=switch, initial=actual['initial'] is not None,
                            early=actual['scores']['early']['gain'], final=actual['scores']['final']['gain'],
                            active=actual['scores']['final']['active'], cumulative=actual['cumulative_gain'],
                            delay=actual['duration'], recertified=actual['recertified'], raw=actual['any_raw_loss'],
                            paid=actual['paid_loss'], scope=actual['scope_failure'],
                            reused=sum(t['reused'] for t in actual['trials'][1:]),
                            circuit=sum(cause == 'command_pair_pressure_loss' for _, cause in actual['alarms'])))
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    laws = ('observation',) if args.smoke else ('observation', 'actions', 'misdirected')
    draws = (2098720,) if args.smoke else range(2098730, 2098746)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for batch in pool.map(case, product(laws, draws), chunksize=2) for row in batch])
