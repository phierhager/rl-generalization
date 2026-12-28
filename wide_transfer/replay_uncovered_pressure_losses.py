"""Diagnose monitoring delays on authenticated, loss-selected histories from the last panel."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path

from confirmatory.study import write_csv
from wide_transfer import coherent_window_transfer_portfolio as previous
from wide_transfer import uncovered_route_pressure_development as development


def selected(source):
    for shard in sorted(source.glob(f'*{development.disclosed.tasks.STORAGE}-*.jsonl.gz')):
        with gzip.open(shard, 'rt') as stream:
            for row in map(json.loads, stream):
                if row['arms'][previous.PRIMARY]['any_raw_loss']:
                    yield row['family'], row['law'], row['draw']


def compare(identity):
    family, law, draw = identity
    rows = []
    for arm in ('circuit_with_fallback', 'frequent_fallback_circuit'):
        result = development.evaluate(identity, monitor=development.ARMS[arm], namespace=previous.NAMESPACE)
        trace, = result['arms'].values()
        alarms = [(point - result['switch'], cause) for point, cause in trace['alarms'] if point >= result['switch']]
        delay, cause = alarms[0] if alarms else (None, None)
        rows.append(dict(arm=arm, family=family, law=law, draw=draw, previous_loss=True, raw_loss=trace['any_raw_loss'],
                         withdrawn=bool(alarms), first_alarm=cause, first_delay=delay,
                         active=trace['scores']['final']['active']))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verified-source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    identities = tuple(selected(args.verified_source))
    if len(identities) != 13 or len(set(identities)) != 13:
        raise ValueError('provide the authenticated storage traces including all 13 prior operating losses')
    with ProcessPoolExecutor(max_workers=4) as pool:
        write_csv(args.output, [row for group in pool.map(compare, identities) for row in group])


if __name__ == '__main__':
    main()
