"""Replay the new qualifier on disclosed tasks before any external task selection."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
from types import SimpleNamespace
from unittest.mock import patch

from wide_transfer import recurrent_context_transfer_evaluation as context
from wide_transfer import recurrent_context_transfer_panel as disclosed
from wide_transfer import recurrent_feedback_transfer_evaluation as transfer
from wide_transfer import recurrent_feedback_transfer_study as study
from wide_transfer.recurrent_global_screen import surveyed_proposal


NAMESPACE = 'disclosed-feedback-transfer-engineering'
ARGS = (NAMESPACE, disclosed.FAMILIES, disclosed.regimes, disclosed.Episodes, disclosed.reference, disclosed.witness,
        disclosed.enforced_floor, disclosed.raw_return, disclosed.ceiling)
PANEL = transfer.Evaluation(*ARGS, nominations=disclosed.NOMINATIONS)
PREVIOUS = context.Evaluation(*ARGS, nominations=disclosed.NOMINATIONS)


def compare(identity):
    row = PANEL.case(*identity)
    transfer.validate(PANEL, row, identity)
    candidate = deepcopy(row['arms'][transfer.ARMS[0]])
    if not candidate['refused']:
        for score in candidate['scores'].values():
            for key in ('feedback_active', 'feedback_revisions', 'feedback_charge'):
                del score[key]
    builders = dict(zip(context.ARMS, (surveyed_proposal, context.balanced), strict=True))
    with patch.object(context, 'BUILDERS', builders):
        earlier = PREVIOUS.case(*identity)['arms'][context.ARMS[-1]]
    if candidate != earlier:
        raise ValueError('the held-out evaluator changed the preceding context controller')
    checksum = sha256(json.dumps(row, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    return identity, checksum, PANEL.aggregate(*identity[:2], [row])


def main(workers):
    shares = {family: study.QUALIFICATION_SHARDS if spec.qualified else study.REFUSAL_SHARDS
              for family, spec in disclosed.FAMILIES.items()}
    known = SimpleNamespace(PANEL=PANEL, DRAWS=study.DRAWS, ENGINEERING=study.ENGINEERING, SHARDS=shares, lock=disclosed.lock,
                            NOMINATIONS=disclosed.NOMINATIONS, MEMORY_FAMILY=disclosed.MEMORY_FAMILY, regimes=disclosed.regimes)
    if len(study.matrix(known)['include']) != 200:
        raise ValueError('the preselection test needs all source partitions')
    roster = [(family, law, study.ENGINEERING) for family in disclosed.FAMILIES for law in disclosed.regimes(family)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        checks = list(pool.map(compare, roster, chunksize=2))
    cells = []
    for identity, checksum, scores in checks:
        print(*identity, checksum)
        cells.extend(scores)
    print('report', sha256(json.dumps(transfer.verdict(cells), sort_keys=True).encode()).hexdigest())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=2)
    main(parser.parse_args().workers)
