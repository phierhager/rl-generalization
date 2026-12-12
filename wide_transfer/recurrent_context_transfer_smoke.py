"""Check the balanced context evaluation on disclosed mechanisms before task selection."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
from types import SimpleNamespace

from wide_transfer import recurrent_replication_panel as disclosed
from wide_transfer.recurrent_context_transfer_evaluation import EARLY_CLOCK, Evaluation, decode, encode, verdict
from wide_transfer.recurrent_context_transfer_study import DRAWS, ENGINEERING, QUALIFICATION_SHARDS, REFUSAL_SHARDS, matrix, validate
from wide_transfer.recurrent_memory_recovery import EARLY_CONTEXT
from wide_transfer.recurrent_option_learning import ANY
from wide_transfer.recurrent_replication_evaluation import Evaluation as Previous


NAMESPACE = 'disclosed-context-transfer-engineering'
ARGS = (NAMESPACE, disclosed.FAMILIES, disclosed.regimes, disclosed.Episodes, disclosed.reference, disclosed.witness,
        disclosed.enforced_floor, disclosed.raw_return, disclosed.ceiling)
PANEL = Evaluation(*ARGS, nominations=disclosed.NOMINATIONS)
ORIGINAL = Previous(*ARGS, nominations=disclosed.NOMINATIONS)
MEMORY_FAMILY = 'latent_skill_retention'


def compare(identity):
    row = PANEL.case(*identity)
    validate(PANEL, row, identity)
    survey = deepcopy(row['arms']['survey'])
    if not survey['refused']:
        del survey['scores'][EARLY_CLOCK]
        for score in survey['scores'].values():
            for key in ('context_charge', 'context_eligible', 'memory_active'):
                del score[key]
    if survey != ORIGINAL.case(*identity)['arms']['survey_then_check']:
        raise ValueError('the transfer evaluator changed the frozen survey trajectory')
    payload = json.dumps(row, sort_keys=True, separators=(',', ':')).encode()
    return identity, sha256(payload).hexdigest(), PANEL.aggregate(*identity[:2], [row])


def main(workers):
    partitions = {family: QUALIFICATION_SHARDS if spec.qualified else REFUSAL_SHARDS
                  for family, spec in disclosed.FAMILIES.items()}
    known = SimpleNamespace(PANEL=PANEL, DRAWS=DRAWS, ENGINEERING=ENGINEERING, SHARDS=partitions, MEMORY_FAMILY=MEMORY_FAMILY,
                            NOMINATIONS=disclosed.NOMINATIONS, regimes=disclosed.regimes, lock=disclosed.lock)
    if len(matrix(known)['include']) != 200:
        raise ValueError('the source fixture must use all 200 matrix assignments')
    for policy in (((EARLY_CONTEXT, 1, 43), (1, 2), (2,)), ((ANY, (1,)),)):
        if decode(json.loads(json.dumps(encode(policy)))) != policy:
            raise ValueError('serialization must preserve exactly the executable candidate')

    identities = [(family, law, ENGINEERING) for family in disclosed.FAMILIES for law in disclosed.regimes(family)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        checks = list(pool.map(compare, identities, chunksize=2))
    cells = []
    for identity, digest, scores in checks:
        print(*identity, digest)
        cells.extend(scores)
    print('report', sha256(json.dumps(verdict(cells, MEMORY_FAMILY), sort_keys=True).encode()).hexdigest())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=2)
    main(parser.parse_args().workers)
