"""Read the outcome scope of a fitted map in the crossing task's public encoding."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

from confirmatory.study import write_csv
from wide_transfer import interventional_motion_external_panel as design
from wide_transfer.interventional_motion_external_tasks import BLUE, GRID_BASE, RED
from wide_transfer.interventional_motion_transfer import ARMS, PHASES
from wide_transfer.monitored_composition_evaluation import live_at
from wide_transfer.readout_recovery_attribution import authenticated_rows


MAP_ARMS = ARMS[1:]
SCOPE = 'valid', 'both', 'wrong', 'neither', 'unaligned', 'missing'


def target_scope(ticket, law):
    counts = Counter()
    if ticket is None:
        return counts
    _, _, _, fields, targets = ticket[1][0][0]
    recoded = law == 'observation'
    scale = 3 if recoded else 1
    true_goal, wrong_goal = (BLUE, RED) if law == 'objective' else (RED, BLUE)
    places = {scale*GRID_BASE**index: index for index in range(4)}
    for heading, (field, labels) in enumerate(zip(fields, targets, strict=True)):
        if not field:
            counts['missing'] += 1
            continue
        base, residue, *_ = field
        index = places.get(residue)
        if index is None or base != GRID_BASE or (index+recoded) % 4 != heading:
            counts['unaligned'] += 1
            continue
        correct = true_goal+int(index == 0) in labels
        wrong = wrong_goal+int(index == 0) in labels
        category = {(True, True): 'both', (True, False): 'valid',
                    (False, True): 'wrong', (False, False): 'neither'}[correct, wrong]
        counts[category] += 1
    return counts


def diagnose(row, arm):
    ledger, change = row['arms'][arm], row['switch']
    law = row['regime']
    alarms = [event for event in ledger['alarms'] if event['time'] >= change]
    approvals = [attempt for attempt in ledger['receipt']['attempts'] if attempt['approved'] and attempt['start'] >= change]
    delay = alarms[0]['time']-change if alarms else None
    recertification = approvals[0]['finish']-change if approvals else None
    rebound = bool(approvals and approvals[0]['fitted'].get('warm_rebind'))
    incumbent = live_at(ledger['timeline'], change-1)
    unchanged_rebind = bool(rebound and incumbent is not None and approvals[0]['rules'] == incumbent[1])
    clocks = (*row['clocks'], row['early_clock'])
    scopes = {phase: target_scope(live_at(ledger['timeline'], clock), law)
              for phase, clock in zip(PHASES, clocks, strict=True)}
    return dict(delay=delay, renew_delay=recertification, warm=rebound, unchanged_rebind=unchanged_rebind, scope=scopes)


def summarize(groups):
    cells = []
    for (law, arm), values in sorted(groups.items()):
        if len(values) != len(design.DRAWS):
            raise ValueError('each crossing comparison requires the complete registered cohort')
        detected = [value['delay'] for value in values if value['delay'] is not None]
        renewed = [value['renew_delay'] for value in values if value['renew_delay'] is not None]
        for phase in PHASES:
            counts = Counter()
            for value in values:
                counts.update(value['scope'][phase])
            cells.append(dict(law=law, arm=arm, phase=phase, draws=len(values), detected=len(detected),
                median_detection=median(detected) if detected else None, renewed=len(renewed),
                median_recertification=median(renewed) if renewed else None, rebound=sum(value['warm'] for value in values),
                unchanged_rebind=sum(value['unchanged_rebind'] for value in values),
                **{kind: counts[kind] for kind in SCOPE}))
    if set(groups) != {(law, arm) for law in design.regimes(design.TRACK) for arm in MAP_ARMS}:
        raise ValueError('every registered crossing law and map arm needs a goal-scope record')
    return cells


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ('--archives', '--receipts', '--output'):
        parser.add_argument(option, required=True, type=Path)
    args = parser.parse_args()
    groups = defaultdict(list)
    for row in authenticated_rows(args.archives, args.receipts, registration=design):
        if row['family'] == design.TRACK:
            for arm in MAP_ARMS:
                groups[row['regime'], arm].append(diagnose(row, arm))
    write_csv(args.output, summarize(groups))
