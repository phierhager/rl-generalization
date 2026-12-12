"""Summarize timing, oracle margins, and stationary alarms in the checked panel."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

from confirmatory.study import write_csv, write_json
from wide_transfer import repair_validation_panel as panel
from wide_transfer.monitored_composition_evaluation import live_at
from wide_transfer.monitored_stage_counts import verified_shard
from wide_transfer.repair_validation_evaluation import repair_loss
from wide_transfer.repair_validation_transfer import ARMS
from wide_transfer.reset_role_evaluation import paired_lower
from wide_transfer.study import ALPHA_GAIN
from wide_transfer.triggered_audit_transfer import PHASES


def classify(record, clock, arm):
    if live_at(record['timeline'], clock) is not None:
        return 'current_policy'
    repair = record['repair']
    if repair is None:
        return 'no_repair'
    if repair['finish'] > clock:
        return 'repair_pending'
    if repair['approved']:
        return 'withdrawn_after_repair'
    assay = repair['assay']
    if assay is None:
        return 'no_primary'
    if arm == ARMS[1] and not assay['supported']:
        return 'challenge_unverified'
    if repair['candidate'] is None:
        return 'screen_veto'
    return 'proof_failed'


def stages(rows, family, law, phase, arm):
    index = PHASES.index(phase)
    status = defaultdict(int)
    delta, oracle, cut = [], [], []
    repair_starts, repair_finishes, risk_losses = [], [], []
    confirmed_counts = supported = approved = repaired_losses = changes = paired_before_release = 0
    for row in rows:
        record = row['arms'][arm]
        clock = row['clocks'][index]
        status[classify(record, clock, arm)] += 1
        baseline = row['baseline']['value']
        delta.append(record['scores'][phase]['offered_value'] - baseline)
        oracle.append(row['ceiling'] - baseline)
        cut.append(clock)
        repair = record['repair']
        if repair is None:
            continue
        paired_before_release += 1
        repair_starts.append(repair['start'] - row['switch'])
        repair_finishes.append(repair['finish'] - row['switch'])
        if repair['finish'] > clock:
            continue
        confirmed_counts += int(repair['assay'] is not None)
        supported += int(repair['assay'] is not None and repair['assay']['supported'])
        approved += int(repair['approved'])
        changes += int(repair['candidate'] is not None and repair['candidate'] != repair['primary'])
        failed = repair_loss(record, clock)
        repaired_losses += int(failed)
        if failed and arm == ARMS[1]:
            risk_losses.append(dict(family=family, regime=law, draw=row['draw'], phase=phase, supported=repair['assay']['supported'],
                                    candidate=repair['candidate'], control=repair['assay']['control'],
                                    tested_pairs=repair['assay']['result'], ordinary_proof=repair['proof'],
                                    live_losses=[time for time in record['live_losses'] if time <= clock]))
    assert len(delta) == sum(status.values())
    tail = ALPHA_GAIN / (6 * len(ARMS) * len(PHASES) * panel.PANEL.qualifying)
    margins = {f'margin_{target}': paired_lower([d - target / 100 * best for d, best in zip(delta, oracle, strict=True)], tail)
               for target in (80, 90)}
    categories = ('current_policy', 'no_repair', 'repair_pending', 'withdrawn_after_repair', 'no_primary',
                  'challenge_unverified', 'screen_veto', 'proof_failed')
    result = dict(family=family, regime=law, phase=phase, arm=arm, draws=len(rows), gain=mean(delta),
                  point_oracle_upper_fraction=mean(delta) / mean(oracle), **margins,
                  **{key: status[key] for key in categories}, attempts=paired_before_release, tested=confirmed_counts,
                  supported=supported, selected_alternative=changes, approved=approved, post_repair_harm=repaired_losses,
                  clock_median=median(cut), repair_start_lag_median=median(repair_starts) if repair_starts else None,
                  repair_finish_lag_median=median(repair_finishes) if repair_finishes else None)
    return result, risk_losses


def summarize(source, destination):
    files = sorted(source.rglob('*.jsonl.gz'))
    if len(files) != sum(panel.SHARDS.values()):
        raise ValueError('the diagnostics require every registered qualification archive')
    seal = panel.lock()
    grouped = defaultdict(list)
    for path in files:
        _, rows = verified_shard(path, seal)
        for row in rows:
            if not panel.FAMILIES[row['family']].qualified:
                continue
            grouped[row['family'], row['regime']].append(row)
    output, losses, alarms = [], [], []
    for (family, law), rows in sorted(grouped.items()):
        if {row['draw'] for row in rows} != set(panel.DRAWS) or len(rows) != len(panel.DRAWS):
            raise ValueError(f'incomplete draw roster in {family}/{law}')
        if law == 'stationary':
            reasons = Counter(events[0]['cause'] for row in rows
                              if (events := row['arms'][ARMS[1]]['alarms']) and events[0]['time'] <= row['clocks'][-1])
            alarms.append(dict(family=family, regime=law, draws=len(rows), scope=reasons['scope'],
                               raw_loss=reasons['raw_loss'], return_alarm=reasons['return'], relative=reasons['relative']))
        for phase in PHASES:
            for arm in ARMS:
                result, failures = stages(rows, family, law, phase, arm)
                output.append(result)
                losses.extend(failures)
    destination.mkdir(parents=True, exist_ok=True)
    write_csv(destination / 'stages.csv', output)
    write_csv(destination / 'stationary-alarms.csv', alarms)
    if losses:
        write_json(destination / 'validated-losses.json', losses)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    arguments = parser.parse_args()
    summarize(arguments.source, arguments.output)
