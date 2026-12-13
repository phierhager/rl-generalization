"""Seal a readout portfolio against disclosed fixtures before inspecting new tasks."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

from confirmatory.study import file_hash, read_json, write_json
from wide_transfer import acquired_readout_study as development
from wide_transfer import combined_external_panel as supplier
from wide_transfer import cyclic_archive_external_panel as flywheel
from wide_transfer import timed_readout_external_evaluation as external
from wide_transfer.triggered_audit_panel import raw_return
from wide_transfer.verify import ROOT


LOCK = ROOT/'wide_transfer'/'timed-readout-external-learner-lock.json'
REPLAYS = ROOT/'wide_transfer'/'timed-readout-external-freeze-replays.json'
SOURCES = ('.github/workflows/wide-transfer-timed-readout-external-freeze.yml',
           '.github/workflows/wide-transfer-timed-readout-external-panel.yml',
           'WIDE_TRANSFER_TIMED_READOUT_EXTERNAL_FREEZE.md', 'wide_transfer/verify_timed_readout_external.py',
           'wide_transfer/timed_readout_portfolio.py', 'wide_transfer/timed_readout_external_evaluation.py',
           'wide_transfer/timed_readout_external_study.py', 'wide_transfer/timed-readout-external-freeze-replays.json',
           'wide_transfer/acquired-readout-development-verdict.json')
CHECKS = ((flywheel.MEMORY_FAMILY, 'stationary'), (flywheel.MEMORY_FAMILY, 'objective'),
          (supplier.MEMORY_FAMILY, 'actions'), (supplier.MEMORY_FAMILY, 'observation'),
          (development.assay.MEMORY_FAMILY, 'dynamics'), (development.assay.MEMORY_FAMILY, 'objective'),
          (flywheel.ROTOR, 'dynamics'), (supplier.PUMP_FAMILY, 'stationary'),
          (development.REFUSAL, 'unspecified'), (development.REFUSAL, 'misdeclared'))
REGISTRIES = dict(development.REGISTRIES, **{flywheel.ROTOR: flywheel, supplier.PUMP_FAMILY: supplier})
FAMILIES = {family: registry.FAMILIES[family] for family, registry in REGISTRIES.items()}
NOMINATIONS = dict(development.NOMINATIONS, **{flywheel.ROTOR: 'dynamics', supplier.PUMP_FAMILY: 'dynamics'})


def regimes(family):
    return REGISTRIES[family].regimes(family)


def construct(family, law, switch, seed):
    return REGISTRIES[family].Episodes(family, law, switch, seed)


def reference(world):
    return REGISTRIES[world.family].reference(world)


def witness(world, law):
    return REGISTRIES[world.family].witness(world, law)


def floor(family, law):
    return REGISTRIES[family].enforced_floor(family, law)


def ceiling(family, law):
    return REGISTRIES[family].ceiling(family, law)


DISCLOSED = external.Evaluation(development.NAMESPACE, FAMILIES, regimes, construct, reference, witness, floor,
                                 raw_return, ceiling, memory_family=development.MEMORY_FAMILY, nominations=NOMINATIONS)


def check(fixture):
    family, law = fixture
    draw = development.ENGINEERING
    row = DISCLOSED.case(family, law, draw)
    external.validate(DISCLOSED, row, (family, law, draw))
    payload = (json.dumps(row, sort_keys=True, separators=(',', ':'), allow_nan=False)+'\n').encode()
    return dict(family=family, law=law, draw=draw, sha256=sha256(payload).hexdigest())


def replay():
    with ProcessPoolExecutor(max_workers=2) as pool:
        return list(pool.map(check, CHECKS))


def manifest():
    return dict(development=development.lock(), sources={name: file_hash(ROOT/name) for name in SOURCES})


def verify():
    if read_json(LOCK) != manifest():
        raise ValueError('the readout learner or evaluation changed after the preselection seal')
    return file_hash(LOCK)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    target = parser.parse_args().output
    signature = verify()
    checked = replay()
    if read_json(REPLAYS) != checked:
        raise ValueError('the disclosed readout portfolio replay changed')
    target.parent.mkdir(parents=True, exist_ok=True)
    write_json(target, dict(learner=signature, engineering_replays=checked))
