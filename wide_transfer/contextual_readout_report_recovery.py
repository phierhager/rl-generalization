"""Compile the original protected readout experiment using its registered arm names."""

import argparse
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import file_hash, read_json
from wide_transfer import contextual_readout_development as study
from wide_transfer import recurrent_screen_study as reports
from wide_transfer.verify import ROOT


ORIGINAL_RUN = 49073854541
ORIGINAL_COMMIT = 'a6feaa243078df336e727382ef6aea1c66b1b79e'
ORIGINAL_LOCK = '4dfb4600922adfad88417edcb11d56744957f14e430836a50c85881dc3f74d7a'
LOCK = ROOT / 'wide_transfer/contextual-readout-report-recovery-lock.json'
SOURCES = ('wide_transfer/contextual_readout_report_recovery.py',
           '.github/workflows/wide-transfer-contextual-readout-report-recovery.yml')


def manifest():
    signature = study.lock()
    if signature != ORIGINAL_LOCK:
        raise ValueError('report recovery requires the exact original experimental registration')
    return dict(source_run=ORIGINAL_RUN, source_commit=ORIGINAL_COMMIT, source_lock=signature,
                files={path: file_hash(ROOT / path) for path in SOURCES})


@contextmanager
def registered_arms():
    config = dict(study.common.CONFIG, ARMS=study.ARMS)
    with patch.object(study.common, 'CONFIG', config):
        yield


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--family', choices=study.FAMILIES)
    args = parser.parse_args()
    if read_json(LOCK) != manifest():
        raise ValueError('the report-only recovery settings changed')
    with registered_arms():
        if args.family is None:
            with patch.multiple(study.runner, **study.SETTINGS):
                study.runner.assemble(study, args.source, args.output)
        else:
            reports.family_report(study, args.family, args.source, args.output)


if __name__ == '__main__':
    main()
