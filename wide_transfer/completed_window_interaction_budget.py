"""Attribute timing headroom using the signed completed-window histories."""

import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv


EARLIEST, LATEST = 8192, 16384
TAG = 'checked_completed_censored_reply'
PRIMARY = 'completed_windows_with_rebind'
NOMINATIONS = {'stochastic_backaction_phase_inspection': 'observation',
               'irreversible_series_bridge_trimming': 'actions'}


def available(delay):
    return min(1., max(0., (LATEST + 1 - delay) / (LATEST + 1 - EARLIEST)))


def certified_timing(record):
    state = record['arms'][PRIMARY]
    edit, cutoff = record['switch'], record['clocks']['final']
    score = state['scores']['final']
    candidate = min((trial for trial in state['trials'] if trial['approval'] and trial['route'] == TAG
                     and edit <= trial['start'] <= trial['finish'] <= cutoff),
                    key=lambda attempt: attempt['finish'], default=None)
    if candidate is None or not score['active']:
        return {}
    return dict(gain=score['gain'], delay=candidate['finish'] - edit, fit=candidate['fit_charge'],
                start=candidate['start'] - edit, audit=candidate['audit_charge'])


def observations(source):
    groups = defaultdict(list)
    checked = set()
    for path in sorted(source.glob('*.jsonl.gz')):
        if not path.name.startswith(tuple(NOMINATIONS)):
            continue
        with gzip.open(path, 'rt', encoding='utf-8') as stream:
            for record in map(json.loads, stream):
                family, law, draw = record['family'], record['law'], record['draw']
                if NOMINATIONS.get(family) != law:
                    continue
                if (family, law, draw) in checked:
                    raise ValueError('the signed draw roster must have unique identities')
                checked.add((family, law, draw))
                groups[family].append(certified_timing(record))
    if set(groups) != set(NOMINATIONS) or any(len(group) != 512 for group in groups.values()):
        raise ValueError('provide all registered histories for the two nominated transfer conditions')
    for family, group in sorted(groups.items()):
        scenarios = {'recorded': lambda row: row['delay'],
                     'same_policy_without_fitting_charge': lambda row: row['delay'] - row['fit'],
                     'same_policy_with_fit_start_at_edit': lambda row: row['delay'] - row['start'],
                     'same_policy_with_only_audit_charge': lambda row: row['audit']}
        for name, adjusted in scenarios.items():
            expected = mean(row['gain'] * available(adjusted(row)) if row else 0. for row in group)
            yield dict(family=family, law=NOMINATIONS[family], scenario=name, draw_count=len(group),
                       retained_repair_count=sum(bool(row) for row in group), standardized_early_gain=expected)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('source', type=Path)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    write_csv(args.output, list(observations(args.source)))
