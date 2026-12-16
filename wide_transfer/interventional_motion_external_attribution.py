"""Measure where the sealed motion learner loses attainable operational gain."""

import argparse
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer import interventional_motion_external_panel as design
from wide_transfer.interventional_motion_transfer import ARMS
from wide_transfer.readout_recovery_attribution import authenticated_rows
from wide_transfer.recurrent_screen_diagnostics import contributions
from wide_transfer.triggered_audit_transfer import PHASES


def attribute(rows):
    expected = {family: set(product(design.regimes(family), design.DRAWS))
                for family, spec in design.FAMILIES.items() if spec.qualified}
    groups = defaultdict(list)
    for row in rows:
        family, law, draw = (row[key] for key in ('family', 'regime', 'draw'))
        if family not in expected:
            continue
        expected[family].remove((law, draw))
        for arm, (phase, clock) in product(ARMS, zip(PHASES, row['clocks'], strict=True)):
            record = row['arms'][arm]
            score = record['scores'][phase]
            parts = contributions(record, clock, phase, row['baseline']['value'], row['ceiling'])
            groups[family, law, arm, phase].append(dict(parts, motion_fit=int(score['motion_fit']),
                fresh_motion=int(score['fresh_motion']), warm_active=int(score['warm_active']),
                effective_operational_share=score['operation']))
    if any(expected.values()):
        raise ValueError('motion gain attribution requires all qualifying draws')
    return [dict(family=family, law=law, arm=arm, phase=phase, draws=len(parts),
                 **{name: mean(row[name] for row in parts) for name in parts[0]})
            for (family, law, arm, phase), parts in sorted(groups.items())]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ('--archives', '--receipts', '--output'):
        parser.add_argument(option, required=True, type=Path)
    args = parser.parse_args()
    rows = authenticated_rows(args.archives, args.receipts, registration=design)
    write_csv(args.output, attribute(rows))
