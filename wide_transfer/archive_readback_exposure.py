"""Attribute readback silence to the opening commands an admitted policy visits."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import partial
import gzip
import json
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import file_hash, read_json, write_csv
from wide_transfer import complete_program_archive_repair as repair
from wide_transfer import live_complete_program_archive as design
from wide_transfer.lease_retention_tasks import DRIVE
from wide_transfer.verified_native_routing_support import signature


def assess(expected):
    samples, approvals = [], []

    class Tap(repair.Attempt):
        def admitted(self, active, candidate, proof, ordinary, floor):
            super().admitted(active, candidate, proof, ordinary, floor)
            approvals.append(candidate[2])

    live = design.live
    original = design.frozen.monitor.watch(live.monitor, [], withdraw=True)
    watch = repair.observe_readback(original, samples, withdraw=True)
    with (patch.multiple(live, panel=design.disclosed, Attempt=partial(Tap, watch_readback=True),
                         restore=design.prior.restore, monitor=watch),
          patch.object(design.prior.parent.reserve, 'NAMESPACE', design.NAMESPACE)):
        header, trace = design.prior.parent.reserve.collect((expected['family'], expected['law'], expected['draw']),
                                                           design.prior.parent.reserve.LEARNED)
    if samples:
        trace['readback_samples'] = samples
    if ({key: value for key, value in expected.items() if key != 'arms'} != header
            or signature(trace) != signature(expected['arms'][design.CHECKED])):
        raise ValueError('readback attribution requires each published checked arm to replay exactly')
    candidate = approvals[0]
    switch = header['switch']
    trials = [trial for trial in trace['trials'] if trial['approval']]
    if len(trials) != len(approvals) or trials[0]['finish'] >= switch:
        raise ValueError('the edited readback comparison requires an admitted pre-edit policy')
    family, aligned, default, assignment = candidate[0][0][2]
    actor = design.prior.programs.Program(family, aligned, default, assignment, -1)
    values = design.prior.programs.PROGRAMS[design.NATIVE]
    commands = design.prior.programs.PublicCribbage.options
    pairs = [tuple(commands[code] for code in values[actor.chosen(packet)]) for packet in range(192)]
    confirmed = [(time, agrees) for time, agrees, _ in samples if time >= switch]
    early = [time for time, reason in trace['alarms'] if reason == repair.ALARM and time >= switch]
    return dict(draw=header['draw'], first_alarm=min(early) - switch if early else None,
                valid_ordinary_checks=len(confirmed), contradictory_checks=sum(not agrees for _, agrees in confirmed),
                affected_openers=sum(first in DRIVE for first, _ in pairs), affected_replies=sum(reply in DRIVE for _, reply in pairs),
                affected_replies_at_unchanged_openings=sum(first not in DRIVE and reply in DRIVE for first, reply in pairs),
                preedit_final_signature=signature(candidate), signed_trace=signature(trace),
                final_gain=trace['scores']['final']['gain'], fresh=any(t['start'] >= switch for t in trials))


def cohort(root):
    verified = read_json(root / 'verification.json')
    if verified['registration'] != design.lock() or verified['shards'] != 80 or verified['matched_draws'] != 2560:
        raise ValueError('complete signed archive evaluation must precede the readback attribution')
    histories = []
    with (root / 'signed-sources.csv').open(newline='', encoding='utf-8') as file:
        for row in csv.DictReader(file):
            if (row['task'], row['law']) != (design.NATIVE, 'actions'):
                continue
            payload = root / 'source' / f"{row['task']}-{row['law']}-{row['shard']}.jsonl.gz"
            if file_hash(payload) != row['sha256']:
                raise ValueError('the readback replay source must authenticate')
            with gzip.open(payload, 'rt', encoding='utf-8') as stream:
                histories.extend(map(json.loads, stream))
    if len(histories) != len(design.DRAWS) or {row['draw'] for row in histories} != set(design.DRAWS):
        raise ValueError('the full registered native edit must be present')
    return sorted(histories, key=lambda row: row['draw'])


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--verified', type=Path, required=True)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--workers', type=int, default=4)
    args = cli.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, list(pool.map(assess, cohort(args.verified))))
