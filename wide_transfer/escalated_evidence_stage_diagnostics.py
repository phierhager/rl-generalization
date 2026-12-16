"""Decompose frozen gain snapshots and summarize charged escalation evidence."""

import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
from statistics import mean, median

from confirmatory.study import write_csv
from wide_transfer.escalated_evidence_external import FAMILIES


PHASES = 'early', 'sampled', 'final'


def snapshot(group, phase):
    scores = [item['scores'][phase] for _, item in group]
    active = [score for score in scores if score['active']]
    shares = [score['share'] for score in active]
    if (any(score['gain'] != 0. for score in scores if not score['active'])
            or any(not 0. <= share <= 1. for share in shares)):
        raise ValueError('gain attribution requires retreat when inactive and valid ordinary assignment')
    served = [score['gain'] / score['share'] for score in active if score['share'] > 0.]
    gain = mean(score['gain'] for score in scores)
    return dict(active=len(active), gain=gain,
                gain_when_active=mean(score['gain'] for score in active) if active else None,
                effective_assignment=sum(shares) / len(scores), positive_assignment=len(served),
                raw_gain_when_assigned=mean(served) if served else None,
                gain_if_inactive_were_oracle=gain + 1. - len(active) / len(scores))


def stages(group):
    alarms, initial = Counter(), Counter()
    charges, short, extended, archives, unconfirmed = [], [], [], [], 0
    extended_approvals = spanning_approvals = 0
    for row, item in group:
        switch, final = row['switch'], row['clocks']['final']
        for time, signal in item['alarms']:
            if switch <= time <= final:
                alarms[signal] += 1
        first = item['trials'][0]
        initial[(first['route'] or 'unresolved', first['approval'])] += 1
        charges.append(first['fit_charge'])
        for trial in item['trials']:
            spanning_approvals += trial['approval'] and trial['start'] < switch <= trial['finish'] <= final
            if trial['start'] < switch or trial['finish'] > final:
                continue
            delay = trial['finish'] - switch
            if trial['extended_motion']:
                extended.append(delay)
                extended_approvals += trial['approval']
            if trial['short_motion_check']:
                unconfirmed += (trial['extended_motion'] or not trial['short_motion_approval'])
            if trial['short_motion_approval']:
                short.append(delay)
            if trial['reused'] and trial['approval']:
                archives.append(delay)
    return dict(median_initial_fit=median(charges), median_total_spent=median(item['spent'] for _, item in group),
                approvals_spanning_edit=spanning_approvals,
                short_motion_approvals=len(short), median_short_motion_delay=median(short) if short else None,
                extended_motion_checks=len(extended), extended_motion_approvals=extended_approvals,
                unconfirmed_short_attempts=unconfirmed, median_archived_approval_delay=median(archives) if archives else None,
                alarms=json.dumps(alarms, sort_keys=True),
                initial_routes=json.dumps(sorted((route, approved, count) for (route, approved), count in initial.items())))


def measurements(source):
    groups, seen = defaultdict(list), set()
    for path in sorted(source.glob('*.jsonl.gz')):
        with gzip.open(path, 'rt', encoding='utf-8') as stream:
            for line in stream:
                row = json.loads(line)
                identity = row['family'], row['law'], row['draw']
                if identity in seen:
                    raise ValueError('recovery attribution requires distinct paired draws')
                seen.add(identity)
                if FAMILIES[row['family']].qualified:
                    header = {key: row[key] for key in ('switch', 'clocks')}
                    primary = row['arms']['escalation_watch']
                    for arm, item in row['arms'].items():
                        groups[(*identity[:2], arm)].append((dict(header, matches_primary=item == primary), item))
    if len(groups) != 112 or any(len(group) != 512 for group in groups.values()):
        raise ValueError('provide all 112 protected arm conditions and their entire registered roster')
    for (family, law, arm), group in sorted(groups.items()):
        values = {f'{phase}_{key}': val for phase in PHASES for key, val in snapshot(group, phase).items()}
        yield dict(family=family, law=law, arm=arm, draws=len(group),
                   histories_matching_primary=sum(row['matches_primary'] for row, _ in group),
                   raw_losses=sum(item['any_raw_loss'] for _, item in group), **values, **stages(group))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('verified_shards', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    write_csv(args.output, list(measurements(args.verified_shards)))
