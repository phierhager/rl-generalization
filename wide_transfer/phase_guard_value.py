"""Compute the exact attainable gain under a disclosed phase-control reading guard."""

import argparse
from pathlib import Path
from statistics import mean

import numpy as np

from confirmatory.study import file_hash, read_csv, read_json, write_csv
from wide_transfer.live_replicated_scope_transfer_external_tasks import PhaseUnwrapping, TRACK
from wide_transfer.verify import ROOT


TICKS = (-2, -1, 1, 2)
GOAL_REFRESH, PULSE, MEAN_GRADE = .21, .28, (.982 + 1.) / 2.
TURNS = PhaseUnwrapping.horizon - 1
PHASES = PhaseUnwrapping.size
PHASE, GOAL, TICK = np.ix_(np.arange(PHASES), np.arange(PHASES), TICKS)
NEXT = (PHASE + TICK + np.array((*PhaseUnwrapping.shifts, 0))[:, None, None, None]) % PHASES
DISTANCE = np.minimum((NEXT - GOAL) % PHASES, (GOAL - NEXT) % PHASES)
PAYOUT = MEAN_GRADE * np.exp(-.48 * (DISTANCE - DISTANCE[:-1].min(axis=0)))
PAYOUT[-1] = 0.
GREEDY = np.argmax(PAYOUT[:-1], axis=0)
GREEDY_INDEX = GREEDY[None, ...]


def reading_code(pulse):
    task = PhaseUnwrapping
    token = (GOAL * 5 + TICK + 2) * (task.size + 1) + pulse
    return (task.scale * token + task.offset) % task.modulus


PULSE_CODE, HIDDEN_CODE = reading_code(PHASE), reading_code(PhaseUnwrapping.sentinel)


def guarded_value(known, *, optimize, turns=TURNS):
    """Return expected normalized gain for the phase controller or guarded witness."""
    if turns < 1:
        raise ValueError('the phase-control horizon must be positive')
    readings = np.asarray(sorted(known)) if known is not None else None
    pulse_ok = True if readings is None else np.isin(PULSE_CODE, readings)
    hidden_ok = True if readings is None else np.isin(HIDDEN_CODE, readings)
    future = np.zeros((PHASES, PHASES))
    for _ in range(turns):
        action_values = PAYOUT + future[NEXT, GOAL]
        allowed = (np.max(action_values, axis=0) if optimize
                   else np.take_along_axis(action_values, GREEDY_INDEX, axis=0)[0])
        keep = action_values[-1]
        visible = np.where(pulse_ok, allowed, keep).mean(axis=2)
        hidden = np.where(hidden_ok, allowed, keep).mean(axis=2)
        average = PULSE * visible + (1. - PULSE) * hidden
        future = (1. - GOAL_REFRESH) * average + GOAL_REFRESH * average.mean(axis=1, keepdims=True)
    return float(visible.mean() / turns)


def read_phase_draws(verified):
    report = read_json(verified / 'verification.json')
    frozen = read_json(ROOT / 'wide_transfer/local-scope-first-assignment-credit-verification.json')
    if report != frozen:
        raise ValueError('require the independently verified first-assignment source')
    receipt = {int(row['shard']): row['source_sha256'] for row in read_csv(
        ROOT / 'wide_transfer/local-scope-first-assignment-credit-signed-source-receipts.csv')
        if (row['family'], row['law']) == (TRACK, 'observation')}
    rows = []
    for shard in range(8):
        name = f'{TRACK}-observation-{shard}.json'
        source = verified / 'source' / name
        if file_hash(source) != receipt[shard]:
            raise ValueError('a phase source has a mismatched digest')
        payload = read_json(source)
        if payload['registration'] != frozen['registration']:
            raise ValueError('phase vocabularies must come from the registered fit')
        rows.extend(payload['rows'])
    if sorted(row['draw'] for row in rows) != list(range(2318300, 2318556)):
        raise ValueError('require each previously scored phase draw exactly once')
    return sorted(rows, key=lambda row: row['draw'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verified', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    unguarded = guarded_value(None, optimize=True)
    if abs(unguarded - MEAN_GRADE) > 1.e-12 or guarded_value(set(), optimize=True) != 0.:
        raise ValueError('empty and full guard controls must recover zero and the exact grade')
    rows = []
    for row in read_phase_draws(args.verified):
        old = row['repeated_credit']
        known = set(old['vocabulary'])
        optimum, witness = guarded_value(known, optimize=True), guarded_value(known, optimize=False)
        if not 0. <= witness <= optimum <= unguarded + 1.e-12:
            raise ValueError('the restricted witness must be feasible under the same guard')
        rows.append(dict(draw=row['draw'], known=len(known), optimum=optimum, witness=witness,
                         full_optimum=unguarded, sampled_witness=old['gains']['guarded_witness'],
                         sampled_teacher=old['gains']['teacher_labels'],
                         sampled_terminal=old['gains']['terminal_return']))
    write_csv(args.output, rows)
    for field in tuple(rows[0])[1:]:
        values = [row[field] for row in rows]
        print(field, mean(values), min(values), max(values))


if __name__ == '__main__':
    main()
