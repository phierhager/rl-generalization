"""Reuse a simulation when no wider candidate can distinguish the arms."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import read_json, write_csv
from wide_transfer import live_local_history_scope_study as disclosed
from wide_transfer import live_local_scope_transfer_external as external


learner = disclosed.learner
CONTROL, WIDE, LOCAL = disclosed.ARMS


def compare(panel, identity, namespace):
    capacity = learner.verified_guard.prior.capacity
    offered = False

    def observe_offer(*args, **kwargs):
        nonlocal offered
        offered = True
        return capacity(*args, **kwargs)

    with patch.object(learner, 'panel', panel):
        with patch.object(learner.verified_guard.prior, 'capacity', observe_offer):
            header, wide = learner.collect(identity, WIDE, namespace)
        if offered:
            original_header, original = learner.collect(identity, CONTROL, namespace)
            local_header, local = learner.collect(identity, LOCAL, namespace)
            if header != original_header or header != local_header:
                raise ValueError('all arms must share the concealed edit and scoring clocks')
        else:
            original, local = deepcopy(wide), deepcopy(wide)
            for event in original.get('binding_events', ()):
                if event.pop('wider_offer', False) or event.pop('wider_nomination', False):
                    raise ValueError('a shared trace must contain no wider proposal')
    return dict(header, arms={CONTROL: original, WIDE: wide, LOCAL: local}), 3 if offered else 1


def check(case):
    external_panel, job = case
    if external_panel:
        panel, study = external, external.study
        fixture = read_json(external.FIXTURE)
    else:
        panel, study = disclosed.panel, disclosed
        fixture = read_json(disclosed.ROOT / disclosed.FIXTURE)
    family, law = job['task'], job['law']
    identity = family, law, study.ENGINEERING
    row, simulations = compare(panel, identity, study.NAMESPACE)
    digest = sha256(json.dumps(row, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
    if digest != fixture[f'{family}:{law}']:
        raise ValueError('the shared trace must exactly reproduce the frozen independent-arm fixture')
    return dict(panel='external' if external_panel else 'disclosed', family=family, law=law,
                draw=study.ENGINEERING, simulations=simulations, trace_sha256=digest)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    cases = [(False, job) for job in disclosed.matrix(1)] + [(True, job) for job in external.matrix(1)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, list(pool.map(check, cases)))
