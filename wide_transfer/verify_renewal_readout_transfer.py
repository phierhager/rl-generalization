"""Seal the renewal learner on disclosed cases before choosing new mechanisms."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

from confirmatory.study import file_hash, read_json, write_json
from wide_transfer import contextual_readout_development as matched
from wide_transfer import readout_boundary_panel as boundary
from wide_transfer import renewal_readout_transfer as study
from wide_transfer import repeated_readout_external_panel as previous
from wide_transfer.verify import ROOT
from wide_transfer.verify_readout_boundary import commitment


LOCK = ROOT / 'wide_transfer/renewal-readout-learner-lock.json'
REPLAYS = ROOT / 'wide_transfer/renewal-readout-freeze-replays.json'
SOURCES = ('WIDE_TRANSFER_RENEWAL_READOUT_FREEZE.md', '.github/workflows/wide-transfer-renewal-readout-freeze.yml',
           '.github/workflows/wide-transfer-renewal-readout-transfer.yml', 'wide_transfer/renewal_readout_transfer.py',
           'wide_transfer/renewal_readout_proposals.py', 'wide_transfer/readout_signature_watch.py',
           'wide_transfer/readout_alphabet_transport.py', 'wide_transfer/transposed_readout_repair.py',
           'wide_transfer/predictable_lease_watch.py', 'wide_transfer/sequential_readout_entry.py',
           'wide_transfer/verify_renewal_readout_transfer.py', 'wide_transfer/renewal-readout-freeze-replays.json',
           'wide_transfer/contextual-readout-development-panel-verdict.json',
           'wide_transfer/contextual-readout-development-signed-source-receipts.csv',
           'wide_transfer/repeated-readout-external-panel-verdict.json')
CHECKS = ((previous, previous.ENGINEERING, (*((family, law) for family, edit in previous.NOMINATIONS.items()
                                              for law in ('stationary', edit)), (previous.REFUSAL, 'misdeclared'))),
          (boundary, matched.ENGINEERING, (*((family, law) for family, edit in boundary.NOMINATIONS.items()
                                             for law in ('stationary', edit)), (boundary.CONTINUOUS, 'observation'),
                                         (boundary.MEMORY_FAMILY, 'observation'), (boundary.MEMORY_FAMILY, 'aliased'),
                                         (boundary.REFUSAL, 'unspecified'))))


def cases(registration):
    source = registration.PANEL
    return study.Evaluation(source.namespace, registration.FAMILIES, registration.regimes, registration.Episodes,
                            registration.reference, registration.witness, registration.floor, registration.raw_return,
                            registration.ceiling, memory_family=registration.MEMORY_FAMILY, nominations=registration.NOMINATIONS)


def check(panel, draw, item):
    family, law = item
    identity = family, law, draw
    row = panel.case(*identity)
    study.validate(panel, row, identity)
    return commitment(row)


def replay():
    result = []
    with ProcessPoolExecutor(max_workers=2) as pool:
        for registration, draw, items in CHECKS:
            result.extend(pool.map(partial(check, cases(registration), draw), items))
    return result


def manifest():
    return dict(disclosed_comparison=matched.lock(), prior_qualification=previous.lock(),
                sources={name: file_hash(ROOT / name) for name in SOURCES})


def verify():
    if read_json(LOCK) != manifest():
        raise ValueError('the frozen renewal learner or declared evaluation changed')
    return file_hash(LOCK)


def report(output):
    signature = verify()
    rows = replay()
    if rows != read_json(REPLAYS):
        raise ValueError('a frozen disclosed renewal decision changed')
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, dict(learner=signature, disclosed_replays=rows))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    report(parser.parse_args().output)
