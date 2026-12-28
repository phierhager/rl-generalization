"""Replay stale gain approvals against a matched world with a later objective edit."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import read_csv, write_csv
from wide_transfer import scoped_gain_screen_development as entry
from wide_transfer.verify import ROOT


RECORDS = ROOT / 'wide_transfer/scoped-gain-screen-drift-engineering.csv'


@dataclass(frozen=True)
class OutcomeWindow:
    start: int
    finish: int
    commitments: tuple[tuple[int, bool], ...]
    observed: str


def observed_audit(identity, arm, change):
    outcomes = []
    reset = entry.authenticated_reset

    def observe(native, checked, policy, mode, floor, score):
        ordinary = native.pressure_capability().catalogue.ordinary
        if mode != ordinary or native.discovery_scope != (arm == entry.SHARED):
            return reset(native, checked, policy, mode, floor, score)
        commits = []
        original = native.task.update
        start = native.spent

        def update(command, regime, active):
            opportunity = native.task.schedule.get(native.task.age)
            if opportunity is not None and opportunity[1] == 3:
                order = opportunity[0]
                commits.append((native.spent - 1, native.task.target(order, 'objective') == order))
            original(command, regime, active)

        with patch.object(native.task, 'update', update):
            result = reset(native, checked, policy, mode, floor, score)
        trial, raw, _, valid = result
        if not valid or len(commits) != native.task.surfaces:
            raise ValueError('the outcome replay needs all validated engraving commitments')
        payload = json.dumps((trial.observation, trial.trace, raw), separators=(',', ':'), allow_nan=False).encode()
        outcomes.append(OutcomeWindow(start, native.spent, tuple(commits), sha256(payload).hexdigest()))
        return result

    with patch.object(entry, 'authenticated_reset', observe):
        result = entry.evaluate(identity, arm, switch=change)
    return result, outcomes


def compare(row):
    identity = row['family'], row['law'], int(row['draw']), row['candidate']
    arm, switch = row['arm'], int(row['switch'])
    measured, episodes = observed_audit(identity, arm, switch)
    if any(str(value) != row[key] for key, value in measured.items()):
        raise ValueError('instrumented traces must reproduce the original gain audit records')
    later, control = observed_audit(identity, arm, 20_000)
    if not later['approved'] or len(control) != len(episodes) or any(
            (observed.start, observed.finish) != (unchanged.start, unchanged.finish)
            for observed, unchanged in zip(episodes, control, strict=True)):
        raise ValueError('both objective clocks must produce matched gain observation opportunities')
    latest, unaffected = episodes[-1], control[-1]
    last_commit = latest.commitments[-1][0]
    current_commitments = [invariant for clock, invariant in latest.commitments if clock >= switch]
    identical_latest = latest.observed == unaffected.observed
    return dict(arm=arm, draw=int(row['draw']), switch=switch, last_trial_start=latest.start,
                approval_clock=measured['charge'], last_payoff_commitment=last_commit,
                final_return=measured['last_gain_payout'], identical_last_trial=identical_latest,
                identical_gain_history=all(a.observed == b.observed for a, b in zip(episodes, control, strict=True)),
                edit_after_last_commitment=switch > last_commit,
                current_commitments=len(current_commitments), goal_invariant_current_commitments=sum(current_commitments),
                identical_last_trial_sha256=latest.observed if identical_latest else None)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--workers', type=int, default=4)
    args = cli.parse_args()
    rows = [row for row in read_csv(RECORDS) if row['approved_after_edit'] == 'True']
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, list(pool.map(compare, rows)))
