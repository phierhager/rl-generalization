"""Reproduce disclosed archive repairs and qualification plumbing before task selection."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from types import SimpleNamespace

from wide_transfer import recurrent_archive_transfer_evaluation as transfer
from wide_transfer import recurrent_archive_transfer_study as study
from wide_transfer import recurrent_archive_transforms_development as development
from wide_transfer import recurrent_feedback_transfer_panel as disclosed


PANEL = transfer.Evaluation('disclosed-archive-transfer-engineering', disclosed.FAMILIES, disclosed.regimes,
                            disclosed.Episodes, disclosed.reference, disclosed.witness, disclosed.enforced_floor,
                            disclosed.raw_return, disclosed.ceiling, nominations=disclosed.NOMINATIONS)
REPAIRS = (('latent_laminate_curing', 'objective', 1851290), ('cable_tension', 'actions', 1851291),
           ('latent_archive_restoration', 'objective', 1851292), ('latent_skill_retention', 'dynamics', 1851293),
           ('native_beacon_tracking', 'actions', 1851294))


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def qualification(identity):
    row = PANEL.case(*identity)
    transfer.validate(PANEL, row, identity)
    return identity, digest(row), PANEL.aggregate(*identity[:2], [row])


def match_development(identity):
    family = identity[0]
    source = development.PANELS[family]
    panel = transfer.Evaluation(development.NAMESPACE, {family: source.FAMILIES[family]}, source.regimes,
                                source.Episodes, source.reference, source.witness, source.enforced_floor,
                                source.raw_return, source.ceiling, nominations={family: development.previous.NOMINATIONS[family]})
    row = panel.case(*identity)
    transfer.validate(panel, row, identity)
    released = row['arms'][transfer.ARMS[-1]]['scores'][transfer.PHASES[-2]]['archive_released']
    for ledger in row['arms'].values():
        for score in ledger['scores'].values():
            for key in transfer.TELEMETRY:
                del score[key]
    if row != development.case(identity):
        raise ValueError('the qualification changed the registered learner on a disclosed draw')
    return identity, digest(row), released


def main(workers):
    shares = {family: study.QUALIFICATION_SHARDS if spec.qualified else study.REFUSAL_SHARDS
              for family, spec in disclosed.FAMILIES.items()}
    known = SimpleNamespace(PANEL=PANEL, DRAWS=study.DRAWS, ENGINEERING=study.ENGINEERING, SHARDS=shares,
                            lock=disclosed.lock, NOMINATIONS=disclosed.NOMINATIONS,
                            MEMORY_FAMILY=disclosed.MEMORY_FAMILY, regimes=disclosed.regimes)
    if len(study.matrix(known)['include']) != 200:
        raise ValueError('the preselection check must cover the complete source matrix')
    roster = [(family, law, study.ENGINEERING) for family in disclosed.FAMILIES for law in disclosed.regimes(family)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        repairs = list(pool.map(match_development, REPAIRS, chunksize=1))
        checks = list(pool.map(qualification, roster, chunksize=2))
    if sum(released for _, _, released in repairs) < 2:
        raise ValueError('the equivalence replays must exercise archived releases')
    for identity, checksum, released in repairs:
        print('development', *identity, checksum, released)
    cells = []
    for identity, checksum, scores in checks:
        print('qualification', *identity, checksum)
        cells.extend(scores)
    print('report', digest(transfer.verdict(cells)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=2)
    main(parser.parse_args().workers)
