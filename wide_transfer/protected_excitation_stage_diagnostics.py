"""Explain where verified protected excitation histories reached or left admission."""

import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path

from confirmatory.study import write_csv
from wide_transfer import protected_excitation_external as design


study = design.study


def measure(source):
    conditions, seen = defaultdict(Counter), set()
    registered_draws = set(study.DRAWS)
    for path in sorted(source.glob('*.jsonl.gz')):
        with gzip.open(path, 'rt', encoding='utf-8') as stream:
            for line in stream:
                row = json.loads(line)
                family, law, draw = (row[item] for item in ('family', 'law', 'draw'))
                if draw not in registered_draws or (family, law, draw) in seen or set(row['arms']) != set(study.ARMS):
                    raise ValueError('each registered draw must contain exactly the four registered arms')
                seen.add((family, law, draw))
                for arm, trace in row['arms'].items():
                    counts = conditions[family, law, arm]
                    counts['draws'] += 1
                    counts['refused'] += bool(trace.get('refused'))
                    if trace.get('refused'):
                        continue
                    evidence = trace['protected_excitation']
                    counts['scout_draws'] += bool(evidence['scouts'])
                    counts['scout_supported_draws'] += bool(evidence['supported'])
                    counts['fitting_draws'] += bool(evidence['fit_trials'])
                    counts['identified_draws'] += bool(evidence['delay_checks'])
                    counts['nominated_draws'] += bool(evidence['nominations'])
                    if evidence['delay_checks']:
                        counts[f'delay_{evidence["last_delay"]}_draws'] += 1
                    counts['scout_interactions'] += evidence['scout_charge']
                    counts['fit_interactions'] += evidence['charge']
                    admitted = [entry for entry in trace['trials']
                                if entry['route'] == study.proposals.live.TAG and entry['approval']]
                    counts['admitted_draws'] += bool(admitted)
                    repairs = [trial['finish'] for trial in admitted if trial['start'] >= row['switch']]
                    counts['repaired_by_early_draws'] += any(finish <= row['clocks']['early'] for finish in repairs)
                    counts['repaired_by_final_draws'] += any(finish <= row['clocks']['final'] for finish in repairs)
                    active = study.proposals.live.slot.routes.active_route(row, arm, 'final')
                    counts['delay_final_draws'] += active == study.proposals.live.TAG
                    counts['any_route_final_draws'] += active is not None
                    counts['raw_loss_draws'] += trace['any_raw_loss']
                    counts['paid_loss_draws'] += trace['paid_loss']
                    counts['scope_failure_draws'] += trace['scope_failure']
    expected = {(family, law, arm) for family in design.FAMILIES for law in design.regimes(family) for arm in study.ARMS}
    if set(conditions) != expected or any(counts['draws'] != len(registered_draws) for counts in conditions.values()):
        raise ValueError('supply the complete independently authenticated scientific roster')
    fields = sorted({key for counts in conditions.values() for key in counts})
    return [dict(family=family, law=law, arm=arm, **{key: counts[key] for key in fields})
            for (family, law, arm), counts in sorted(conditions.items())]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    write_csv(args.output, measure(args.source))
