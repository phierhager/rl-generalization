"""Compare a pressure-review service with signed earlier operating-loss histories."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
import gzip
import json

from confirmatory.study import read_csv, write_csv
from wide_transfer import live_numeric_transition_pressure_development as treatment
from wide_transfer import live_ordinary_readout_credit_external as panel
from wide_transfer.verify import ROOT


INCIDENTS = ROOT / 'wide_transfer/live-ordinary-readout-credit-external-pressure-incident-timing.csv'


def evaluate(identity, *, sources):
    family, law, draw = identity
    shard = (draw - panel.study.DRAWS[0]) % panel.SHARDS
    source = sources / f'{family}-{law}-{shard}.jsonl.gz'
    with gzip.open(source, 'rt') as stream:
        original = next(row for row in map(json.loads, stream) if row['draw'] == draw)
    matched = treatment.paired(panel, identity, panel.study.NAMESPACE)
    old = original['arms'][treatment.CONTROL]
    primary = matched['arms'][treatment.PRESSURE]
    exact = json.loads(json.dumps(matched['arms'][treatment.CONTROL])) == old
    if not exact or not old['any_raw_loss'] or original['switch'] != matched['switch']:
        raise ValueError('the signed raw-loss baseline must reproduce for every replay')
    return dict(family=family, law=law, draw=draw, switch=matched['switch'],
                original_raw_alarm=next(time for time, cause in old['alarms'] if cause == 'raw_loss'),
                forecast=next(iter(primary.get('numeric_transition_alarms', ())), None),
                review=next((event['start'] for event in primary.get('triggered_pressure', ())), None),
                pressure_alarm=next((event['finish'] for event in primary.get('triggered_pressure', ())
                                     if event['cause'] == 'command_pair_pressure_loss'), None),
                augmented_raw=primary['any_raw_loss'],
                augmented_raw_alarm=next((time for time, cause in primary['alarms'] if cause == 'raw_loss'), None),
                baseline_exact=exact)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--sources', type=Path, required=True)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--workers', type=int, default=4)
    args = cli.parse_args()
    cases = [(row['family'], row['law'], int(row['draw'])) for row in read_csv(INCIDENTS) if row['arm'] == treatment.CONTROL]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, list(pool.map(partial(evaluate, sources=args.sources), cases)))
