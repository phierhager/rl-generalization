"""Attribute oracle shortfall and verify the contributing readout repair stages."""

import argparse
from collections import defaultdict
from csv import DictReader
from itertools import product
from math import isclose
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer import readout_recovery_external_panel as panel
from wide_transfer.observable_cycle_archive_diagnostic import source_rows
from wide_transfer.readout_recovery_external_evaluation import ARMS, PHASES


ACTIVITY = ('warm_attempts', 'warm_validations', 'warm_successful_fits', 'warm_proposals', 'warm_approvals',
            'fresh_warm_active', 'fresh_readout_active', 'fresh_distinct_producers')


def contribution(row, score):
    floor = row['baseline']['value']
    width = row['ceiling']-floor
    present, operation = score['active'], score['operation']
    realized = score['guarded']['value']-floor
    offered = (score['offered_value']-floor)/width
    unavailable = 1.-int(present)
    allocation = present-operation
    decision = operation*(1.-realized/width)
    if not isclose(unavailable+allocation+decision+offered, 1., rel_tol=0., abs_tol=1e-12):
        raise ValueError('availability, operation, and policy value must account for all offered gain')
    return dict(available=int(present), effective_operational_share=operation, offered_fraction=offered,
                active_candidate_gain=realized*present, availability_gap=unavailable, allocation_gap=allocation,
                decision_quality_gap=decision, detected_edit=int(score['detected_edit']),
                detected_charge=score['observed_detection_charge'], **{name: score[name] for name in ACTIVITY})


def report_rows(rows, output, *, registration=panel, arms=ARMS):
    expected = {family: set(product(registration.regimes(family), registration.DRAWS))
                for family, spec in registration.FAMILIES.items() if spec.qualified}
    groups = defaultdict(list)
    for row in rows:
        family, law, draw = row['family'], row['regime'], row['draw']
        if family not in expected:
            continue
        expected[family].remove((law, draw))
        for arm, phase in product(arms, PHASES):
            score = row['arms'][arm]['scores'][phase]
            groups[family, law, arm, phase].append(contribution(row, score))
    if any(expected.values()):
        raise ValueError('every registered qualifying draw must contribute to the shortfall identity')
    data = []
    for (family, law, arm, phase), trials in sorted(groups.items()):
        measures = {key: mean(trial[key] for trial in trials) for key in trials[0] if key != 'detected_charge'}
        delays = [trial['detected_charge'] for trial in trials if trial['detected_edit']]
        data.append(dict(family=family, law=law, arm=arm, phase=phase, draws=len(trials),
                         charge_to_detection=mean(delays) if delays else None, **measures))
    write_csv(output, data)


def authenticated_rows(archives, receipts, *, registration=panel):
    families = {family for family, spec in registration.FAMILIES.items() if spec.qualified}
    with receipts.open(newline='', encoding='utf-8') as stream:
        sources = [row for row in DictReader(stream) if row['family'] in families and row['engineering'] == 'False']
    identities = {(entry['family'], int(entry['shard'])) for entry in sources}
    expected = {(family, index) for family in families for index in range(registration.SHARDS[family])}
    if len(sources) != len(identities) or identities != expected:
        raise ValueError('each qualifying signed archive must be present exactly once')
    signature = registration.lock()
    for entry in sources:
        yield from source_rows(archives, entry, int(entry['shard']), signature, registration=registration, family=entry['family'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('--archives', '--receipts', '--output'):
        parser.add_argument(name, required=True, type=Path)
    parser.add_argument('--repeated-readout', action='store_true')
    args = parser.parse_args()
    registration, arms = panel, ARMS
    if args.repeated_readout:
        from wide_transfer import repeated_readout_external_panel as registration
        from wide_transfer.repeated_readout_external_evaluation import ARMS as arms
    rows = authenticated_rows(args.archives, args.receipts, registration=registration)
    report_rows(rows, args.output, registration=registration, arms=arms)
