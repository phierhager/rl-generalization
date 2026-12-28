"""Attribute admission, pressure withdrawal, and loss in the verified matched panel."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import mean
from types import SimpleNamespace
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import clock_pressure_alarm_attribution as alarms
from wide_transfer import matched_pressure_transfer_external as design


def admission(source):
    groups = defaultdict(list)
    for path in sorted(source.glob('*.jsonl.gz')):
        for row in design.study.harness.read_records(path):
            for arm, history in row['arms'].items():
                if history.get('refused'):
                    continue
                attempts = history['trials']
                groups[row['family'], row['law'], arm].append((attempts, history['exposed']))
    for (family, law, arm), group in sorted(groups.items()):
        statuses = Counter(attempt['status'] for attempts, _ in group for attempt in attempts)
        yield dict(family=family, law=law, arm=arm, draws=len(group),
                   any_proposal_missing=sum(any(a['status'] == 'proposal_missing' for a in attempts)
                                            for attempts, _ in group),
                   any_audit=sum(any(a['audit_charge'] for a in attempts) for attempts, _ in group),
                   any_unresolved_gain=sum(any(a['status'] == 'gain_unresolved' for a in attempts) for attempts, _ in group),
                   ever_approved=sum(any(a['approval'] for a in attempts) for attempts, _ in group),
                   exposed=sum(bool(exposed) for _, exposed in group),
                   mean_fit_charge=mean(sum(a['fit_charge'] for a in attempts) for attempts, _ in group),
                   mean_audit_charge=mean(sum(a['audit_charge'] for a in attempts) for attempts, _ in group),
                   fit_status=json.dumps(statuses, sort_keys=True))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--source', type=Path, required=True)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    design.lock()
    args.output.mkdir(parents=True, exist_ok=True)
    study = design.study
    comparison = SimpleNamespace(ARMS=study.ARMS, FULL=study.PAIRED, CHECKED_FULL=study.SPREAD,
                                 harness=study.harness, timely=study.inherited.timely)
    with patch.object(alarms, 'study', comparison):
        timing, incidents = alarms.observations(args.source)
    write_csv(args.output / 'matched-pressure-transfer-external-alarm-attribution.csv', timing)
    write_csv(args.output / 'matched-pressure-transfer-external-incident-timing.csv', incidents)
    write_csv(args.output / 'matched-pressure-transfer-external-admission-attribution.csv', list(admission(args.source)))
