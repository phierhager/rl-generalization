"""Run protected pure-law comparisons of complete commitment policies."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import write_json
from wide_transfer import readout_commitment_search as learner
from wide_transfer import readout_decision_selection as selection
from wide_transfer import readout_response_window_external_panel as panel


FAMILIES = {'escrow':panel.ESCROW, 'thermal':panel.THERMAL}
LAWS = ('stationary', 'dynamics', 'objective', 'observation', 'actions')
DRAWS = tuple(range(1977100,1977104))


def case(identity):
    task, law, draw = identity
    family = FAMILIES[task]
    seed = f'disclosed-complete-commitments:v1:{family}:{draw}'
    arms = {}
    for arm in learner.ARMS:
        world = panel.Episodes(family,law,0,f'{seed}:fit')
        try:
            reference = panel.reference(world)
            rule,proof = learner.propose(world,reference,seed,arm)
            with patch.object(selection,'restore',learner.restore):
                result = selection.admit_and_assess(panel,family,law,seed,rule,world.spent)
            raw = json.dumps(proof,sort_keys=True,allow_nan=False,separators=(',',':')).encode()
            screen = proof.get('receipts',())
            arms[arm] = dict(result, status=proof['status'], sources=proof.get('sources',0),
                             owners=proof.get('owners',()), candidates=proof.get('candidates',0),
                             evidence_sha256=sha256(raw).hexdigest(), profiling_resets=len(screen),
                             unsafe_fit=any(value<world.baseline or not verified for _,value,_,verified in screen))
        finally:
            world.close()
    return dict(task=task,family=family,law=law,draw=draw,arms=arms)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=4) as pool:
        write_json(args.output,list(pool.map(case,product(FAMILIES,LAWS,DRAWS))))
