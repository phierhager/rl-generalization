"""Account for the observed costs of delay recertification after an edit."""

import argparse
import gzip
import json
from pathlib import Path
from statistics import median

from confirmatory.study import write_csv
from wide_transfer import protected_excitation_external as design


def analyze(source):
    tag = design.study.proposals.live.TAG
    repaired = {}
    for family, law in design.NOMINATIONS.items():
        for shard in sorted(source.glob(f'{family}-{law}-*.jsonl.gz')):
            with gzip.open(shard, 'rt', encoding='utf-8') as stream:
                for line in stream:
                    row = json.loads(line)
                    changed, early, final = row['switch'], row['clocks']['early'], row['clocks']['final']
                    for arm, trace in row['arms'].items():
                        trials = [entry for entry in trace['trials'] if changed <= entry['start'] <= final]
                        for route in ('any', 'delay'):
                            group = repaired.setdefault((family, law, arm, route), [])
                            eligible = [entry for entry in trials if entry['approval'] and entry['finish'] <= final
                                        and (route == 'any' or entry['route'] == tag)]
                            if not eligible:
                                continue
                            first = min(eligible, key=lambda entry: entry['finish'])
                            signal = min((time for time, _ in trace['alarms'] if changed <= time <= first['start']),
                                         default=None)
                            started, finished = first['start'], first['finish']
                            fit, audit = first['fit_charge'], first['audit_charge']
                            group.append(dict(alarm=None if signal is None else signal - changed, start=started - changed,
                                              fit=fit, audit=audit, end=finished - changed, by_early=finished <= early,
                                              without_fit=finished - fit <= early, without_audit=finished - audit <= early,
                                              without_both=finished - fit - audit <= early))
    fields = ('alarm', 'start', 'fit', 'audit', 'end')
    flags = ('by_early', 'without_fit', 'without_audit', 'without_both')
    rows = []
    for (family, law, arm, route), group in sorted(repaired.items()):
        delays = {key: [item[key] for item in group if item[key] is not None] for key in fields}
        typical = {f'median_{key}': median(values) if values else None for key, values in delays.items()}
        counts = {key: sum(item[key] for item in group) for key in flags}
        rows.append(dict(family=family, law=law, arm=arm, route=route, repaired_by_final=len(group),
                         **typical, **counts))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    write_csv(args.output, analyze(args.source))
