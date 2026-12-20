"""Reconstruct live serial repair times from the independently matched development histories."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from csv import DictReader
from pathlib import Path

from confirmatory.study import write_csv
from wide_transfer import live_directed_serial_evidence_development as service
from wide_transfer.verified_native_routing_support import signature


def measure(source):
    identity = source['family'], source['law'], int(source['draw'])
    header, trace = service.collect(identity, source['arm'])
    if signature(trace) != source['trace']:
        raise ValueError('the timing replay changed the recorded development history')
    family, law, draw = identity
    trials = [row for row in trace['trials'] if row['start'] >= header['switch'] and row['approval']]
    early_window = header['clocks']['early'] - header['switch']
    result = dict(family=family, law=law, draw=draw, arm=source['arm'], early_window=early_window,
                  approved=bool(trials), trace=source['trace'])
    if not trials:
        return result
    first = min(trials, key=lambda row: row['finish'])
    additions = {event['start']: event.get('serial_reward_evidence', {}).get('charge', 0)
                 for event in trace['binding_events']}
    wait = first['start'] - header['switch']
    fitting, audit = first['fit_charge'], first['audit_charge']
    extension = additions.get(first['start'], 0)
    delay = first['finish'] - header['switch']
    if delay != wait + fitting + audit or extension > fitting:
        raise ValueError('the early repair delay must reconcile to the recorded fit and audit')
    return dict(result, delay=delay, fit=fitting, audit=audit, extension=extension, wait=wait,
                ready=delay <= early_window, ready_if_immediate=fitting + audit <= early_window,
                ready_if_no_extension=delay - extension <= early_window)


if __name__ == '__main__':
    reader = argparse.ArgumentParser(description=__doc__)
    reader.add_argument('--source', type=Path, required=True)
    reader.add_argument('--output', type=Path, required=True)
    reader.add_argument('--workers', type=int, default=3)
    args = reader.parse_args()
    families = service.evidence.FREQUENCY, service.evidence.CORRELATION
    with args.source.open(encoding='utf-8', newline='') as file:
        sources = [row for row in DictReader(file) if row['family'] in families and row['law'] == 'observation']
    expected = {(family, draw, arm) for family in families for draw in service.DRAWS for arm in service.ARMS}
    if len(sources) != len(expected) or {(r['family'], int(r['draw']), r['arm']) for r in sources} != expected:
        raise ValueError('require all original paired development draws for both observation edits')
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, list(pool.map(measure, sources)))
