"""Apply the authenticated public-history report checks to its frozen successor."""

from collections import Counter, defaultdict
import gzip
import json
from unittest.mock import patch

from wide_transfer import verify_public_history_reuse_external_report as verification


SIGNED_REPLAY = verification.replay
SIGNED_RECOVER = verification.recover


def recover(metadata, output, seal, *, partial):
    receipts, histories, stages = SIGNED_RECOVER(metadata, output, seal, partial=partial)
    if not partial:
        discovery_diagnostics(output, stages)
    return receipts, histories, stages


def discovery_diagnostics(output, stages):
    observed = defaultdict(Counter)
    entry = defaultdict(Counter)
    for archive in sorted(output.glob('*.jsonl.gz')):
        with gzip.open(archive, 'rt', encoding='utf-8') as stream:
            for line in stream:
                row = json.loads(line)
                for arm, outcome in row['arms'].items():
                    key = row['family'], row['law'], arm
                    for trial in outcome.get('trials', ()):
                        finding = trial.get('public_history_status')
                        if finding:
                            observed[key][finding] += 1
                            if finding in ('checked_variable_event', 'candidate', 'decision_rebound'):
                                decision = 'command_pair_pressure_loss' if trial['failed_repair_challenge'] else trial['status']
                                entry[key][f'{finding}/{decision}'] += 1
    for item in stages:
        key = item['family'], item['law'], item['arm']
        item['public_history_status'] = json.dumps(observed[key], sort_keys=True)
        item['public_history_entry'] = json.dumps(entry[key], sort_keys=True)


def replay(item):
    from wide_transfer import variable_history_transfer_external as design

    with patch.object(verification, 'design', design):
        return SIGNED_REPLAY(item)


def main():
    from wide_transfer import variable_history_transfer_external as design

    with patch.multiple(verification, design=design, replay=replay, recover=recover):
        verification.main()


if __name__ == '__main__':
    main()
