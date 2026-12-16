"""Verify an exact lower-cost search for packed fields on disclosed scout logs."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from importlib import import_module
from itertools import product
import json
from pathlib import Path
from statistics import median
from time import process_time_ns

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import command_readout_evidence_development as readout
from wide_transfer import live_ordinary_readout_credit_development as live
from wide_transfer import recipe_probe_excitation_development as probes
from wide_transfer.live_recipe_excitation_external_tasks import BUOYANCY


DRAWS = range(2306080, 2306084)
NAMESPACE = 'engineering-exact-efficient-readout-search'


def filtered_fields(fit, assigned, command_count, *, search_residue=readout.SEARCH_RESIDUE):
    groups = [np.sort(fit[assigned == command]) for command in range(command_count)]
    if min(map(len, groups)) < readout.ANCHORS:
        return
    lower, upper = (np.asarray([group[index] for group in groups]) for index in (0, -1))
    middle = np.asarray([group[len(group) // 2] for group in groups])
    limit = min(search_residue, int(np.max(fit))) + 1
    for width in range(2, command_count + 1):
        for start in range(1, limit, 2048):
            divisors = np.arange(start, min(start + 2048, limit))
            labels = (lower[None, :] // divisors[:, None]) % width
            distinguishable = labels.min(axis=1) != labels.max(axis=1)
            divisors, labels = divisors[distinguishable], labels[distinguishable]
            for anchor in (upper, middle):
                agree = np.all((anchor[None, :] // divisors[:, None]) % width == labels, axis=1)
                divisors, labels = divisors[agree], labels[agree]
            for offset in range(0, len(divisors), 128):
                selection = slice(offset, offset + 128)
                divisor, mapping = divisors[selection], labels[selection]
                predicts = (fit[None, :] // divisor[:, None]) % width == mapping[:, assigned]
                valid = np.all(predicts, axis=1)
                for step, bindings in zip(divisor[valid], mapping[valid], strict=True):
                    yield width, int(step), tuple(map(int, bindings))


def timed(method, fit, assigned, command_count, limit):
    measurements, result = [], None
    for _ in range(3):
        start = process_time_ns()
        result = tuple(method(fit, assigned, command_count, search_residue=limit))
        measurements.append(process_time_ns() - start)
    return result, median(measurements)


def fixture():
    rng = np.random.default_rng(2306079)
    for actions, cutoff in product((2, 3, 4), (1, 37, 919)):
        assigned = np.repeat(np.arange(actions), 16)
        fit = rng.integers(0, 400, size=len(assigned)) * 10 + assigned
        for labels in (assigned, rng.permutation(assigned)):
            old = tuple(readout.fields(fit, labels, actions, search_residue=cutoff))
            new = tuple(filtered_fields(fit, labels, actions, search_residue=cutoff))
            if old != new:
                raise ValueError('the filtered search changed the exact ordered field list')


def evaluate(case):
    module, family, law, draw = case
    panel = import_module(module)
    (histories, commands, fallback, _, _, _), _ = live.ordinary.credit.protected_scout(
        panel, (family, law, draw), f'{NAMESPACE}:{family}:{draw}', count=readout.FITTING, with_witness=False)
    tape = readout.tape(probes.reads(histories, fallback), commands)
    if tape is None:
        return []
    fit, assignments = tape
    results = []
    for index, lag in enumerate(readout.LAGS):
        standard, time_old = timed(readout.fields, fit, assignments[:, index], len(commands), live.SEARCH_RESIDUE)
        filtered, time_new = timed(filtered_fields, fit, assignments[:, index], len(commands), live.SEARCH_RESIDUE)
        if standard != filtered:
            raise ValueError('a fitted field or command mapping changed on the same authenticated histories')
        payload = json.dumps(standard, separators=(',', ':'), allow_nan=False).encode()
        results.append(dict(family=family, law=law, draw=draw, lag=lag, decisions=len(fit),
                            field_count=len(standard), field_sha256=sha256(payload).hexdigest(),
                            ordinary_cpu_ns=time_old, filtered_cpu_ns=time_new))
    return results


def cases():
    from wide_transfer import live_recipe_excitation_external as panel

    for family, law, draw in product((*readout.FAMILIES, BUOYANCY), ('stationary', 'dynamics', 'observation'), DRAWS):
        yield (panel if family == BUOYANCY else readout.FAMILIES[family]).__name__, family, law, draw


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--workers', type=int, default=4)
    args = cli.parse_args()
    fixture()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for group in pool.map(evaluate, cases()) for row in group])
