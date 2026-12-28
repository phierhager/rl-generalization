"""Attribute discovery, gain certification and repair in authenticated assignment histories."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import mean, median

from confirmatory.study import write_csv
from wide_transfer import repeated_history_transfer_external as panel


def observations(source, *, engineering=False):
    study = panel.study
    expected = {(family, law, draw) for family in panel.FAMILIES for law in panel.regimes(family)
                for draw in ((study.ENGINEERING,) if engineering else study.DRAWS)}
    seen = set()
    stages, repair_delays = defaultdict(Counter), defaultdict(list)
    findings, audits, incidents = defaultdict(Counter), defaultdict(Counter), []
    history_gain, other_gain = defaultdict(list), defaultdict(list)
    active_route = study.live.service.BASE_LEARNER.live.slot.routes.active_route
    for path in sorted(source.glob('*.jsonl.gz')):
        for row in study.harness.read_records(path):
            key = row['family'], row['law'], row['draw']
            if key in seen or key not in expected or set(row['arms']) != set(study.ARMS):
                raise ValueError('require the complete authenticated draw and arm roster')
            seen.add(key)
            if row['family'] == panel.REFUSAL:
                continue
            for arm, trace in row['arms'].items():
                cell = (*key[:2], arm)
                count = stages[cell]
                attempted = trace['history_return']
                trials = [trial for trial in trace['trials'] if trial['route'] == study.live.TAG]
                approved = [trial for trial in trials if trial['approval']]
                switch, clocks = row['switch'], row['clocks']
                final_route = active_route(row, arm, 'final')
                if final_route == study.live.TAG:
                    history_gain[cell].append(trace['scores']['final']['gain'])
                elif final_route is not None:
                    other_gain[cell].append(trace['scores']['final']['gain'])
                first = next((trial['finish'] for trial in approved if
                              switch <= trial['start'] <= trial['finish'] <= clocks['final']), None)
                if first is not None:
                    repair_delays[cell].append(first - switch)
                count.update(dict(draws=1, any_scout=bool(attempted), history_audited=any(t['audit_charge'] for t in trials),
                                  offered=any(fit['stage'] == 'screen_passed' for fit in attempted),
                                  initial_history=any(trial['start'] == 0 for trial in approved),
                                  history_approved=bool(approved), history_repaired=first is not None,
                                  history_repaired_early=first is not None and first <= clocks['early'],
                                  extra_charged=sum(fit['charge'] for fit in attempted)))
                findings[cell].update(fit['stage'] for fit in attempted)
                audits[cell].update(trial['status'] or 'unresolved' for trial in trials)
                loss = next((time for time, cause in trace['alarms'] if cause == 'raw_loss'), None)
                assessment_losses = [phase for phase, score in trace['scores'].items() if score['raw_loss']]
                if trace['any_raw_loss'] or assessment_losses or trace['scope_failure'] or trace['paid_loss']:
                    checked = [r for r in trace['sequence_renewals'] if loss is not None and switch <= r[0] <= r[1] <= loss]
                    incidents.append(dict(family=key[0], law=key[1], draw=key[2], arm=arm, switch=switch,
                                          loss_alarm=loss, operating_raw_loss=trace['any_raw_loss'],
                                          assessment_losses=json.dumps(assessment_losses), paid_loss=trace['paid_loss'],
                                          scope_failure=trace['scope_failure'], post_edit_checks_before_loss=len(checked),
                                          latest_checked_mode=checked[-1][2] if checked else None))
    if seen != expected:
        raise ValueError('one or more registered draw histories are missing')
    summary = []
    for cell, counts in sorted(stages.items()):
        family, law, arm = cell
        delays = repair_delays[cell]
        summary.append(dict(family=family, law=law, arm=arm, **counts,
                            median_history_repair=median(delays) if delays else None,
                            final_history_assignments=len(history_gain[cell]),
                            final_gain_when_history_active=mean(history_gain[cell]) if history_gain[cell] else None,
                            other_final_assignments=len(other_gain[cell]),
                            final_gain_when_other_active=mean(other_gain[cell]) if other_gain[cell] else None,
                            scout_stages=json.dumps(findings[cell], sort_keys=True),
                            history_audit_status=json.dumps(audits[cell], sort_keys=True)))
    return summary, incidents


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--source', type=Path, required=True)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--engineering', action='store_true')
    args = cli.parse_args()
    panel.lock()
    summary, incidents = observations(args.source, engineering=args.engineering)
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / 'attribution.csv', summary)
    write_csv(args.output / 'incidents.csv', incidents)
