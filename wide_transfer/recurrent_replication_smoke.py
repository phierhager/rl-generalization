"""Prove that the added adaptation measurement leaves all learner decisions unchanged."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
import json
from types import SimpleNamespace

from wide_transfer import recurrent_screen_panel as disclosed, recurrent_screen_study as study
from wide_transfer.recurrent_replication_evaluation import Evaluation, verdict
from wide_transfer.recurrent_replication_study import DRAWS, ENGINEERING, QUALIFICATION_SHARDS, REFUSAL_SHARDS, matrix
from wide_transfer.recurrent_screen_evaluation import Evaluation as Screening


NOMINATIONS = dict(native_piston_channel='actions', chromatographic_cut='objective', intermittent_checkpoint='dynamics')
ARGS = ('disclosed-replication-engineering', disclosed.FAMILIES, disclosed.regimes, disclosed.Episodes,
        disclosed.reference, disclosed.witness, disclosed.enforced_floor, disclosed.raw_return, disclosed.ceiling)
ORIGINAL = Screening(*ARGS)
PANEL = Evaluation(*ARGS, nominations=NOMINATIONS)


def compare(identity):
    family, law, _ = identity
    assessed = PANEL.case(*identity)
    study.validate(PANEL, assessed, identity)
    if NOMINATIONS.get(family) == law:
        comparison = deepcopy(assessed)
        for ledger in comparison['arms'].values():
            for score in ledger['scores'].values():
                del score['incumbent']
        if comparison != ORIGINAL.case(*identity):
            raise ValueError('an additional incumbent assessment changed the frozen learning trajectory')
    encoded = json.dumps(assessed, sort_keys=True, separators=(',', ':')).encode()
    return identity, sha256(encoded).hexdigest(), PANEL.aggregate(family, law, [assessed])


def main(workers):
    old = disclosed.FAMILIES
    partitions = {family: QUALIFICATION_SHARDS if spec.qualified else REFUSAL_SHARDS for family, spec in old.items()}
    fixture = SimpleNamespace(PANEL=PANEL, DRAWS=DRAWS, ENGINEERING=ENGINEERING, SHARDS=partitions,
                              NOMINATIONS=NOMINATIONS, regimes=disclosed.regimes, lock=disclosed.lock)
    size = len(matrix(fixture)['include'])
    if size != 200:
        raise ValueError('the replication matrix must preserve the frozen partition size')
    roster = [(family, law, ENGINEERING) for family in old for law in disclosed.regimes(family)]
    if workers == 1:
        pairs = list(map(compare, roster))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            pairs = list(pool.map(compare, roster, chunksize=2))
    cells = []
    for identity, digest, scores in pairs:
        print(*identity, digest)
        cells.extend(scores)
    final = json.dumps(dict(matrix=size, cells=cells, verdict=verdict(cells)), sort_keys=True,
                       separators=(',', ':')).encode()
    print('report', sha256(final).hexdigest())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=1)
    main(parser.parse_args().workers)
