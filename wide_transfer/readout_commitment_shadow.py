"""Replay commitment-coverage alarms on signed native readout histories."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from csv import DictReader
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import acquired_readout_roles as readout
from wide_transfer import budget_clock_watch as clock_watch
from wide_transfer import readout_recovery_external_evaluation as evaluation
from wide_transfer import readout_recovery_external_panel as panel
from wide_transfer import readout_recovery_external_study as study
from wide_transfer import recurrent_failure_budget_development as lifecycle
from wide_transfer.humanoid_readout_lag_diagnostic import ARM, FAMILY, SHARDS
from wide_transfer.monitored_composition_transfer import MONITOR_TAIL
from wide_transfer.observable_cycle_archive_diagnostic import source_rows
from wide_transfer.study import upper_binomial


LAWS = ('stationary', 'dynamics')
RUN = evaluation.run


@dataclass(frozen=True)
class Coverage:
    reached: int
    supported: int

    @property
    def complete(self):
        return self.reached > 0 and self.reached == self.supported


def commitment_coverage(policy, trial):
    """Replay the admitted actor on authenticated before-action observations."""
    actor = policy.base
    if not isinstance(actor, readout.ReadoutPolicy):
        return None
    state = actor.start(trial.observation)
    reached = supported = 0
    for remaining, command, outcome in trial.trace:
        _, cue, memory, _ = state
        if remaining > 1 and cue in actor.cues and cue not in actor.producers:
            reached += 1
            if None not in memory and actor.choose((cue, *memory)) == command and command != actor.fallback:
                supported += 1
        state = actor.advance(state, command, outcome.observation)
    return Coverage(reached, supported)


def capture(admission, service):
    """Instrument the recorded procedure without changing any decisions or rewards."""
    def watch(native, reference, seed, floor, score, arm, **options):
        if arm != ARM:
            return RUN(native, reference, seed, floor, score, arm, **options)
        original = lifecycle.run

        def observed(world, baseline, active_seed, bound, measure, name, *, entry_reset, **settings):
            paired = lifecycle.authenticated_pair
            ordinary = world.pressure_capability().catalogue.ordinary

            def entry(native, checked, policy, mode, floor, score):
                start = checked.spent
                result = entry_reset(native, checked, policy, mode, floor, score)
                trial, raw, _, valid = result
                if mode == ordinary and valid and raw >= floor:
                    admission[start] = commitment_coverage(policy, trial)
                return result

            def monitor(native, checked, reference, policy, mode, first, score, floor):
                start = checked.spent
                result = paired(native, checked, reference, policy, mode, first, score, floor)
                trial, raw, _, _, receipts = result
                if mode == ordinary and all(valid for _, valid in receipts) and raw >= floor:
                    service[start] = checked.spent, commitment_coverage(policy, trial)
                return result

            with patch.object(lifecycle, 'authenticated_pair', monitor):
                return original(world, baseline, active_seed, bound, measure, name, entry_reset=entry, **settings)

        with patch.object(lifecycle, 'run', observed):
            return RUN(native, reference, seed, floor, score, arm, **options)

    return watch


def digest(row):
    payload = json.dumps(row, sort_keys=True, separators=(',', ':'), allow_nan=False)+'\n'
    return sha256(payload.encode()).hexdigest()


def examine(document):
    identity, expected = document
    admission, service = {}, {}
    with patch.object(evaluation, 'run', capture(admission, service)):
        row = study.evaluate(identity, panel.__name__)
    if digest(row) != expected:
        raise ValueError(f'the shadow instrumentation altered the signed execution for {identity}')
    receipt = row['arms'][ARM]['receipt']
    initial, *rest = receipt['service']
    release, index, _ = initial
    stop = min(rest[0][0], row['clocks'][-1]) if rest else row['clocks'][-1]
    audit = receipt['attempts'][index]['audit']
    cutoff = next((end for end, _ in receipt['alarms'] if release <= end <= stop), stop)
    original = next((end for end, _ in receipt['alarms'] if release <= end <= stop), None)
    entry = [measure for start, measure in admission.items() if audit['start'] <= start < audit['finish']]
    if not entry or any(measure is None for measure in entry):
        raise ValueError('this shadow audit requires ordinary evidence from a timed readout policy')
    count = len(entry)
    misses = sum(not measure.complete for measure in entry)
    upper = upper_binomial(misses, count, MONITOR_TAIL)
    shadow = clock_watch.ChargedPrior(release, 1.-upper)
    switch = row['switch']
    before = after = missed_before = missed_after = reached_after = supported_after = 0
    alarm = None
    for start, (end, measure) in service.items():
        if start < release or end > cutoff:
            continue
        if measure is None:
            raise ValueError('the first admitted readout policy must remain fixed during service')
        if start >= switch:
            after += 1
            missed_after += not measure.complete
            reached_after += measure.reached
            supported_after += measure.supported
        elif end <= switch:
            before += 1
            missed_before += not measure.complete
        if alarm is None and shadow.add(start, float(measure.complete)):
            alarm = end
    return dict(regime=identity[1], draw=identity[2], source_sha256=expected, release=release, switch=switch,
                entry=count, entry_misses=misses, upper_miss_rate=upper, before=before, missed_before=missed_before,
                after=after, missed_after=missed_after, reached_after=reached_after, supported_after=supported_after,
                original_alarm=original, shadow_alarm=alarm, common_end=cutoff)


def report(archives, receipts, output, workers):
    with receipts.open(newline='', encoding='utf-8') as stream:
        sources = {int(row['shard']): row for row in DictReader(stream)
                   if row['family'] == FAMILY and row['engineering'] == 'False'}
    seal = panel.lock()
    rows = [row for shard in SHARDS for row in source_rows(archives, sources[shard], shard, seal,
                                                          registration=panel, family=FAMILY) if row['regime'] in LAWS]
    examples = {(row['family'], row['regime'], row['draw']): digest(row) for row in rows}
    if any(sum(identity[1] == law for identity in examples) != 48 for law in LAWS):
        raise ValueError('the replay needs all 48 prespecified original draws per law')
    with ProcessPoolExecutor(max_workers=workers) as pool:
        verified = list(pool.map(examine, sorted(examples.items()), chunksize=1))
    write_csv(output, verified)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ('archives', 'receipts', 'output'):
        parser.add_argument(f'--{option}', required=True, type=Path)
    parser.add_argument('--workers', type=int, default=4)
    report(**vars(parser.parse_args()))
