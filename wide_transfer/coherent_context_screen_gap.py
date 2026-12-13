"""Decompose the relay gain gap on registered replays using its known law."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
from hashlib import sha256
import json
from math import comb
from pathlib import Path
from statistics import mean
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import coherent_context_screen as screen
from wide_transfer import coherent_context_screen_study as study
from wide_transfer.lease_retention_tasks import DRIVE
from wide_transfer.live_transition_credit_external_tasks import PassiveRelay


CONTEXTS = tuple(range(PassiveRelay.initial, PassiveRelay.initial + 4))
SAMPLES = tuple(study.DRAWS[16 * index + index % study.SHARDS] for index in range(32))


def delivered_gain(correct):
    return sum(delivered/7*comb(correct, delivered)*.998**delivered*.002**(correct-delivered)
               for delivered in range(6, correct+1))


def exact_gain(plan, initial, law):
    if law not in ('stationary','dynamics'):
        raise ValueError('the relay calculation covers the stationary and changed-delay laws')
    commands = dict(plan)
    bits = initial - PassiveRelay.initial
    gains = []
    for first_direction in range(8):
        count = (first_direction, 7-first_direction)
        matched = 0
        for direction, token in enumerate(PassiveRelay.commitments):
            bit = (bits >> direction) & 1
            for visit in range(count[direction]):
                parity = visit % 2
                desired = DRIVE[bit ^ parity ^ (law == 'stationary')]
                matched += commands.get((token, parity)) == desired
        gains.append(comb(7, first_direction)*delivered_gain(matched)/128)
    return sum(gains)


def optimal(law):
    plans = {initial:tuple(((token, parity), DRIVE[((initial-PassiveRelay.initial) >> direction) & 1
                                                  ^ parity ^ (law == 'stationary')])
                           for direction, token in enumerate(PassiveRelay.commitments) for parity in (0,1))
             for initial in CONTEXTS}
    headroom = mean(exact_gain(plan, initial, law) for initial, plan in plans.items())
    if abs(headroom-delivered_gain(7)) > 1e-12:
        raise ValueError('a complete correct controller must attain the delivery limit')
    return .95*headroom


def decompose(item):
    family, law, draw, expected = item
    trace = {}
    original = screen.fit
    bank_original = screen.plan_bank

    def retain_bank(*args):
        bank = bank_original(*args)
        trace['bank'] = bank
        return bank

    def retain_rules(*args):
        rules, record = original(*args)
        trace['rules'] = rules
        return rules, record

    with patch.multiple(screen, fit=retain_rules, plan_bank=retain_bank):
        row = study.case((family, law, draw))
    wire = (json.dumps(row,sort_keys=True,allow_nan=False,separators=(',',':'))+'\n').encode()
    if sha256(wire).hexdigest() != expected:
        raise ValueError(f'the replay differs from the authenticated scientific row for {law}/{draw}')
    bank = trace.get('bank', ())
    headroom = optimal(law)
    ceiling = .95*mean(max((exact_gain(plan, initial, law) for plan in bank), default=0.) for initial in CONTEXTS)
    output = []
    for arm in study.ARMS:
        rules = trace['rules'][arm]
        routed = dict(rules[0][0][2]) if rules else {}
        selected = .95*mean(exact_gain(routed.get(initial, ()), initial, law) for initial in CONTEXTS)
        certified = selected if row['arms'][arm]['approved'] else 0.
        if selected > ceiling+1e-12 or ceiling > headroom+1e-12:
            raise ValueError('exact bank, selection and deployment values must nest')
        output.append(dict(family=family, law=law, draw=draw, arm=arm, oracle=headroom, bank=ceiling,
                           selected=selected, certified=certified, observed=row['arms'][arm]['offered'],
                           bank_gap=headroom-ceiling, selection_gap=ceiling-selected,
                           admission_gap=selected-certified, record_sha256=expected))
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sources', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    assert set(SAMPLES).issubset(study.DRAWS) and len(SAMPLES) == 32
    work = []
    family = study.scope.panel.RELAY
    for law in ('stationary', 'dynamics'):
        for source in sorted(args.sources.glob(f'{family}-{law}-*.jsonl.gz')):
            with gzip.open(source,'rb') as file:
                for line in file:
                    row = json.loads(line)
                    if row['draw'] in SAMPLES:
                        work.append((family,law,row['draw'],sha256(line).hexdigest()))
    if len(work) != len(set(work)) or len(work) != 2*len(SAMPLES):
        raise ValueError('use every named replay from each ordinary relay law')
    with ProcessPoolExecutor(max_workers=4) as pool:
        write_csv(args.output, [row for results in pool.map(decompose, work) for row in results])
