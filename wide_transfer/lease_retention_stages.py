"""Measure which stages reached a usable controller at each registered clock."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from confirmatory.study import read_json, write_csv
from wide_transfer import lease_retention_panel as design
from wide_transfer.context_repair_diagnostics import registered_cases
from wide_transfer.lease_retention_study import matrix
from wide_transfer.lease_retention_transfer import ARMS
from wide_transfer.monitored_composition_evaluation import live_at
from wide_transfer.triggered_audit_transfer import PHASES


SOURCE_PREFIXES = ('lease-retention-shard-', 'lease-retention-recovered-shard-')


def before(event, field, clock):
    return event is not None and event[field] <= clock


def count_stages(row, arm, phase, clock):
    ledger, switch = row['arms'][arm], row['switch']
    budget, repair, review = (ledger[key] for key in ('budget', 'repair', 'retention'))
    fitted = repair is not None and before(budget, 'fit_finished', clock)
    completed = before(review, 'finish', clock)
    score = ledger['scores'][phase]
    gain = score['offered_value'] - row['baseline']['value']
    return dict(draws=1, selected=ledger['selected'] is not None, initial_audited=ledger['initial_proof'] is not None,
                initial_approved=bool(ledger['initial_proof'] and ledger['initial_proof']['approved']),
                active_before_edit=live_at(ledger['timeline'], switch-1) is not None,
                alarm_pre_edit=any(alarm['time'] < switch for alarm in ledger['alarms']),
                alarm_post_edit=any(switch <= alarm['time'] <= clock for alarm in ledger['alarms']),
                repair_started=before(budget, 'start', clock),
                admission_refused=before(budget, 'finish', clock) and budget['status'] == 'admission_refused',
                fit_exhausted=before(budget, 'finish', clock) and budget['status'] == 'fit_exhausted',
                repair_fit=fitted, fitted_repeat=bool(fitted and repair['candidate'] and repair['candidate'][1]),
                recertified=before(repair, 'finish', clock) and repair['approved'], retention_review=completed,
                pressure_evidence=completed and review.get('pressure_samples', 0) > 0,
                budget_or_capacity_block=completed and review['status'] in ('budget', 'unidentified', 'no_protected_model'),
                protected_loss_before_release=completed and review['status'] in ('probe_loss', 'ordinary_loss'),
                certificate_accepted=completed and review['approved'],
                expiry=before(ledger['lease_retired'], 'time', clock) and ledger['lease_retired']['cause'] == 'expiry',
                active=score['active'], gain=gain, gain_if_active=gain if score['active'] else 0.,
                oracle_width=row['ceiling'] - row['baseline']['value'],
                raw_losses=sum(time <= clock for time in ledger['raw_losses']),
                live_losses=sum(time <= clock for time in ledger['live_losses']),
                completed_requests=sum(time <= clock for time, _ in ledger['retention_times']),
                actual_repeat_responses=score['guarded']['history_responses'])


def report(cache, output):
    source, cells = read_json(cache), defaultdict(Counter)
    for job in matrix(design)['include']:
        family, index = job['family'], job['shard']
        options = [source[name] for prefix in SOURCE_PREFIXES if (name := f'{prefix}{family}-{index}') in source]
        if len(options) != 1:
            raise ValueError('stage accounting requires one original or explicitly recovered artifact per shard')
        for row in registered_cases(design, ARMS, family, index, options[0]):
            if not design.FAMILIES[family].qualified:
                continue
            for phase, clock in zip(PHASES, row['clocks'], strict=True):
                for arm in ARMS:
                    cells[family, row['regime'], arm, phase].update(count_stages(row, arm, phase, clock))
    rows = []
    for (family, law, arm, phase), counts in sorted(cells.items()):
        if counts['draws'] != len(design.DRAWS):
            raise ValueError('a completed stage accounting cell must include its full original roster')
        rows.append(dict(family=family, law=law, arm=arm, phase=phase, **counts,
                         mean_offered_gain=counts['gain'] / counts['draws'],
                         mean_gain_when_active=counts['gain_if_active'] / counts['active'] if counts['active'] else None,
                         offered_oracle_fraction=counts['gain'] / counts['oracle_width']))
    write_csv(output, rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report(args.cache, args.output)
