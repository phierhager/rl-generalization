"""Explain radiative proposal rejection while reproducing signed trial histories."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
from hashlib import sha256
import json
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import write_json
from wide_transfer import clock_context_motion as coded
from wide_transfer import clock_context_motion_evaluation as evaluation
from wide_transfer import clock_context_motion_external as design


def reproduce(receipt):
    identity, digest = receipt
    findings, previews = [], []
    original_nominate, original_roles = coded.nominate, coded.roles

    def nominate(*args, **kwargs):
        programs, diagnostics = original_nominate(*args, **kwargs)
        findings.append(dict(diagnostics, nominated={arm: bool(rules) for arm, rules in programs.items()}))
        return programs, diagnostics

    def roles(words):
        result = original_roles(words)
        previews.append(dict(shape=words.shape, clock=coded.clock(words),
                             roles=(result.period, result.offset, result.contexts) if result else None))
        return result

    with patch.multiple(coded, nominate=nominate, roles=roles):
        trial = evaluation.compare(design, identity)
    encoded = (json.dumps(trial, sort_keys=True, allow_nan=False, separators=(',', ':')) + '\n').encode()
    if sha256(encoded).hexdigest() != digest:
        raise ValueError(f'diagnostic instrumentation changed the history {identity}')
    return dict(identity=identity, sha256=digest, motion_surveys=findings, role_checks=previews)


def first_draws(source):
    receipts = []
    for path in sorted(source.glob(f'{design.tasks.RADIATIVE}-*-0.jsonl.gz')):
        with gzip.open(path, 'rb') as stream:
            first = stream.readline()
        trial = json.loads(first)
        identity = trial['family'], trial['law'], trial['draw']
        receipts.append((identity, sha256(first).hexdigest()))
    required = set(design.regimes(design.tasks.RADIATIVE))
    if len(receipts) != len(required) or {identity[1] for identity, _ in receipts} != required:
        raise ValueError('supply the first signed radiative shard for all seven laws')
    if any(family != design.tasks.RADIATIVE or draw != evaluation.DRAWS[0] for (family, _, draw), _ in receipts):
        raise ValueError('supply the first registered radiative science draw')
    return receipts


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=4) as workers:
        rows = list(workers.map(reproduce, first_draws(args.source)))
    write_json(args.output, rows)
