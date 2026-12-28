"""Stop an archived readout check when protected observations contradict it."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from pathlib import Path
from statistics import mean
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import return_map_transfer_external as earlier
from wide_transfer import return_probe_structure_external as recent
from wide_transfer import return_probe_structure_portfolio as portfolio


replies = portfolio.replies
pure = replies.pure
CHANNEL = next(family for family, law in recent.NOMINATIONS.items() if law == 'observation')
PANEL = {earlier.tasks.GROUP: earlier, CHANNEL: recent}
FRESH, ORIGINAL, MONOTONE, FRAME = 'fresh', 'full_recheck', 'stop_on_contradiction', 'stop_without_landmarks'
ARMS = FRESH, ORIGINAL, MONOTONE, FRAME
NAMESPACE = 'disclosed-sequential-exclusive-reply-recheck'
EMPTY_EPISODES = 2


def consistent(rows, commands, polarity):
    exclusive = []
    for row in rows:
        positives = [2*row[command][positive] > sum(row[command].values())
                     for command, positive in zip(commands, polarity, strict=True)]
        exclusive.append(sum(positives) == 1)
    return len(rows) >= replies.MIN_RECHECK_WINDOWS and mean(exclusive) >= pure.CONSISTENCY


def sequential(trials, reference, specification, *, stop_without_frame, stats):
    raw_frame, commands, polarity, alphabets, _ = specification
    actor = replies.actor(reference, specification, ())
    frame = replies.frame_from(raw_frame)
    folds, empty = ([], []), 0
    stats['attempts'] += 1
    start = trials.world.spent
    try:
        for index in range(replies.RECHECK):
            observations = pure.probe.gather(trials, actor, 1, 'exclusive_refresh_sequential')
            if observations is None:
                return False
            windows, = pure.windows(observations, frame, commands)
            for window in windows:
                for command, alphabet in zip(commands, alphabets, strict=True):
                    counts = window[command]
                    if sum(counts.values()) < 2 or not set(counts) <= set(alphabet):
                        stats['contradictions'] += 1
                        return False
            empty += int(not windows)
            if stop_without_frame and empty == EMPTY_EPISODES:
                stats['empty_frame_stops'] += 1
                return False
            folds[index % 2].extend(windows)
        return all(consistent(fold, commands, polarity) for fold in folds)
    finally:
        stats['recheck_charge'] += trials.world.spent-start


def baseline(trials, reference, specification, *, stats, inherited):
    start = trials.world.spent
    stats['attempts'] += 1
    try:
        return inherited(trials, reference, specification)
    finally:
        stats['recheck_charge'] += trials.world.spent-start


def summarize(design, identity, arm):
    family, law, draw = identity
    stats = dict(attempts=0, contradictions=0, empty_frame_stops=0, recheck_charge=0)
    original = replies.still_supported
    if arm in (MONOTONE, FRAME):
        test = partial(sequential, stop_without_frame=arm == FRAME, stats=stats)
    else:
        test = partial(baseline, stats=stats, inherited=original)
    with patch.object(replies, 'still_supported', test):
        result = portfolio.evaluate(design, identity, portfolio.STRUCTURE if arm == FRESH else portfolio.PRIMARY,
                                    NAMESPACE)
    history, = result['arms'].values()
    repairs = [attempt['finish']-result['switch'] for attempt in history['trials']
               if attempt['approval'] and attempt['route'] == replies.TAG and attempt['start'] >= result['switch']]
    fit = history['return_map_evidence']
    return dict(family=family, law=law, draw=draw, arm=arm, **stats,
                archive_supported=fit['supported_refreshes'], archive_nominations=fit['archive_nominations'],
                early_gain=history['scores']['early']['gain'], final_gain=history['scores']['final']['gain'],
                cumulative_gain=history['cumulative_gain'], final_active=history['scores']['final']['active'],
                repair_delay=min(repairs, default=None), paid_loss=history['paid_loss'],
                any_raw_loss=history['any_raw_loss'], scope_failure=history['scope_failure'])


def compare(identity):
    return [summarize(PANEL[identity[0]], identity, arm) for arm in ARMS]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--first-draw', type=int, required=True)
    parser.add_argument('--draws', type=int, default=16)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    laws = (*pure.LAWS, 'aliased', 'misdirected')
    cases = product(PANEL, laws, range(args.first_draw,args.first_draw+args.draws))
    with ProcessPoolExecutor(max_workers=4) as pool:
        write_csv(args.output, [row for group in pool.map(compare, cases) for row in group])
