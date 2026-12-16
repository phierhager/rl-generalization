"""Compare memory lengths using shared randomized terminal decisions and fresh audits."""

import argparse
from itertools import permutations, product
from pathlib import Path

import numpy as np

from confirmatory.study import write_csv
from wide_transfer.study import upper_binomial


LAWS = 'persistent', 'renewed', 'stale_terminal_burst', 'drifting', 'unidentified'
WINDOWS = (0, 1, 7, 15, 31)
FIT, SELECT, AUDIT, ASSESS = 192, 256, 256, 2048
MAX_REPORTS = 81
TAIL = .05 / 12
COMMANDS = tuple(permutations(range(3)))


def stream(rng, law, size, meanings):
    """Return only the episode's public reports, their count and its scoring command."""
    lengths = rng.integers(57, MAX_REPORTS + 1, size=size)
    times = np.arange(MAX_REPORTS)[None, :]
    first = rng.integers(3, size=size)
    change_to = (first + rng.integers(1, 3, size=size)) % 3
    source = np.broadcast_to(first[:, None], (size, MAX_REPORTS)).copy()
    if law == 'renewed':
        switched = lengths - rng.integers(12, 24, size=size)
        source = np.where(times >= switched[:, None], change_to[:, None], source)
    elif law == 'stale_terminal_burst':
        interrupted = lengths - rng.integers(12, 20, size=size)
        source = np.where(times >= interrupted[:, None], change_to[:, None], source)
    elif law == 'drifting':
        turns = rng.random(source.shape) < .035
        source = (source + np.cumsum(turns * rng.integers(1, 3, size=source.shape), axis=1)) % 3

    goals = first if law == 'stale_terminal_burst' else source[np.arange(size), lengths - 1]
    if law == 'unidentified':
        goals = rng.integers(3, size=size)
    noise = .006 if law == 'drifting' else .13
    error = (rng.random(source.shape) < noise) * rng.integers(1, 3, size=source.shape)
    reports = (source + error) % 3
    return reports, lengths, meanings[goals]


def vote(reports, lengths, window):
    times = np.arange(reports.shape[1])[None, :]
    available = times < lengths[:, None]
    if window:
        available &= times >= lengths[:, None] - window
    totals = np.column_stack([((reports == label) & available).sum(axis=1) for label in range(3)])
    return totals.argmax(axis=1)


def randomized_log(rng, law, size, meanings):
    reports, lengths, desired = stream(rng, law, size, meanings)
    action = rng.integers(3, size=size)
    return reports, lengths, action, np.where(action == desired, 1, -1)


def proposals(log):
    reports, lengths, actions, gains = log
    bank = {}
    for window in WINDOWS:
        labels = vote(reports, lengths, window)
        scores = [int(gains[np.asarray(commands)[labels] == actions].sum()) for commands in COMMANDS]
        bank[window] = np.asarray(COMMANDS[np.argmax(scores)])
    return bank


def screen(log, candidates):
    reports, lengths, action, gain = log
    returns = {window: 3. * float(np.mean(gain * (commands[vote(reports, lengths, window)] == action)))
               for window, commands in candidates.items()}
    return max(returns, key=returns.__getitem__)


def compare(law, draw, *, fit, selection):
    rng = np.random.default_rng(draw)
    meanings = rng.permutation(3)
    candidates = proposals(randomized_log(rng, law, fit, meanings))
    winner = screen(randomized_log(rng, law, selection, meanings), candidates)
    audit = stream(rng, law, AUDIT, meanings)
    assess = stream(rng, law, ASSESS, meanings)
    rows = []
    for arm, window in (('all_reports', 0), ('last_seven', 7), ('latest_report', 1), ('validated_window', winner)):
        reports, lengths, desired = audit
        losses = int((candidates[window][vote(reports, lengths, window)] != desired).sum())
        harm_upper = upper_binomial(losses, AUDIT, TAIL)
        gain_lower = 1. - 2. * harm_upper
        certified = harm_upper <= .05 and gain_lower > 0.
        reports, lengths, desired = assess
        harm = float(np.mean(candidates[window][vote(reports, lengths, window)] != desired))
        rows.append(dict(law=law, draw=draw, arm=arm, window=window, fit=fit, selection=selection,
                         audit=AUDIT, assessed=ASSESS, audit_losses=losses, harm_upper=harm_upper,
                         gain_lower=gain_lower, certified=certified, candidate_harm=harm,
                         offered_harm=harm if certified else 0., offered_gain=1. - 2. * harm if certified else 0.))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--first-draw', type=int, required=True)
    parser.add_argument('--draws', type=int, default=16)
    parser.add_argument('--fit', type=int, default=FIT)
    parser.add_argument('--selection', type=int, default=SELECT)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    cases = product(LAWS, range(args.first_draw, args.first_draw + args.draws))
    if min(args.draws, args.fit, args.selection) < 1:
        parser.error('use positive development sample counts')
    write_csv(args.output, [row for law, draw in cases for row in compare(law, draw, fit=args.fit, selection=args.selection)])
