"""Bound the extra relay gain available from one changed observation-phase action."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from statistics import mean
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import coherent_context_screen_gap as gap
from wide_transfer import coherent_plan_completion_study as study
from wide_transfer.live_transition_credit_external_tasks import PassiveRelay


SAMPLES = tuple(study.DRAWS[16*index + index%study.SHARDS] for index in range(32))


def variants(bank):
    keys = tuple(product(PassiveRelay.commitments, (0,1)))
    yield from bank
    for plan in bank:
        code = dict(plan)
        for key, action in product(keys, PassiveRelay.actions):
            if code.get(key) == action:
                continue
            edited = code.copy()
            edited[key] = action
            yield tuple(sorted(edited.items()))


def offer(bank, law):
    return .95*mean(max((gap.exact_gain(plan, initial, law) for plan in bank),default=0.) for initial in gap.CONTEXTS)


def replay(item):
    family, law, draw, expected = item
    capture = []
    original = study.fit_and_admit

    def collect(family, law, seed, method):
        used = []

        def observe(*args):
            bank = method(*args)
            used.extend(bank)
            return bank

        row = original(family, law, seed, observe)
        capture.append(tuple(used))
        return row

    with patch.object(study, 'fit_and_admit', collect):
        row = study.case((family, law, draw))
    wire = (json.dumps(row,sort_keys=True,allow_nan=False,separators=(',',':'))+'\n').encode()
    if sha256(wire).hexdigest()!=expected:
        raise ValueError(f'the replay must match the registered source for {law}/{draw}')
    results = []
    for arm, bank in zip(study.ARMS, capture, strict=True):
        original_offer = offer(bank, law)
        upper = offer(tuple(dict.fromkeys(variants(bank))),law)
        exact = row['evidence'][arm]['exact_bank_gain']
        if abs(exact-original_offer)>1e-12 or not exact-1e-12 <= upper <= gap.optimal(law)+1e-12:
            raise ValueError('the one-change foresight must reproduce the original and respect the oracle ceiling')
        results.append(dict(family=family,law=law,draw=draw,arm=arm,registered_bank=exact,one_edit_upper=upper,
                            difference=upper-exact,record_sha256=expected))
    return results


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sources',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    work=[]
    family=study.scope.panel.RELAY
    for law in ('stationary','dynamics'):
        for path in sorted(args.sources.glob(f'{family}-{law}-*.jsonl.gz')):
            with gzip.open(path,'rb') as file:
                for line in file:
                    draw=json.loads(line)['draw']
                    if draw in SAMPLES:
                        work.append((family,law,draw,sha256(line).hexdigest()))
    if len(work)!=2*len(SAMPLES) or len({row[:3] for row in work})!=len(work):
        raise ValueError('the diagnostic requires the registered relay sample in both ordinary laws')
    with ProcessPoolExecutor(max_workers=4) as pool:
        write_csv(args.output,[row for result in pool.map(replay,work) for row in result])
