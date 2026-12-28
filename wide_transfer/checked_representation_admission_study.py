"""Register and assemble fresh protected confirmation of screened controllers."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from statistics import mean

from confirmatory.study import file_hash, read_json, write_csv, write_json
from online_split_audit import lower_mean
from wide_transfer import checked_representation_admission_diagnostic as probe
from wide_transfer import sequential_readout_entry as entry
from wide_transfer.verify import ROOT


NAME = 'checked-representation-admission-diagnostic'
LOCK = ROOT / f'wide_transfer/{NAME}-lock.json'
ENGINEERING = f'wide_transfer/{NAME}-engineering.json'
PROTOCOL = 'WIDE_TRANSFER_CHECKED_REPRESENTATION_ADMISSION_DIAGNOSTIC.md'
WORKFLOW = f'.github/workflows/wide-transfer-{NAME}.yml'
SOURCE = ('wide_transfer/checked_representation_admission_study.py',
          'wide_transfer/checked_representation_admission_diagnostic.py', PROTOCOL, WORKFLOW, ENGINEERING)
CASES = (('native_dark_hex_hidden_connections', 'actions'),
         ('stochastic_photon_counter_dead_time', 'dynamics'),
         ('irreversible_sorbent_column_packing', 'objective'))
DRAWS = tuple(range(2314200, 2314456))
SHARDS, MIN_NATIVE_CANDIDATES, SHORT_TEST = 8, 16, 24
TAIL = .05 / (len(CASES) * 9)


def manifest():
    return dict(prior_registration=probe.design.lock(), cases=[list(case) for case in CASES],
                draws=list(DRAWS), shards=SHARDS, shadow_trials=probe.TRIALS, source={path: file_hash(ROOT/path)
                                                                                   for path in SOURCE})


def lock():
    if read_json(LOCK) != manifest():
        raise ValueError('the diagnostic registration changed after freezing')
    return file_hash(LOCK)


def matrix():
    lock()
    return [dict(family=family, law=law, shard=shard)
            for (family, law), shard in product(CASES, range(SHARDS))]


def roster(family, law, shard):
    if (family, law) not in CASES or not 0 <= shard < SHARDS:
        raise ValueError('select a registered diagnostic case and draw shard')
    return [(family, law, draw) for draw in DRAWS[shard::SHARDS]]


def engineer(output):
    lock()
    engineering = read_json(ROOT/ENGINEERING)
    found = []
    for row in engineering:
        expected = row['assessment']
        record = probe.observe((expected['family'], expected['law'], expected['draw']),
                               namespace=probe.design.study.NAMESPACE, count=32)
        if probe.digest(record) != probe.digest(expected) or record['trace_sha256'] != row['signed_trace']:
            raise ValueError('the observer must reproduce the prior signed trace and its diagnostic fixture')
        found.append(dict(row, assessment=record))
    output.mkdir(parents=True, exist_ok=True)
    write_json(output/'engineering.json', found)


def generate(family, law, shard, output, workers):
    registration = lock()
    identities = roster(family, law, shard)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(probe.observe, identities))
    raw = ''.join(json.dumps(row, sort_keys=True, separators=(',', ':'), allow_nan=False)+'\n' for row in rows).encode()
    name = f'{family}-{law}-{shard}'
    output.mkdir(parents=True, exist_ok=True)
    (output/f'{name}.jsonl.gz').write_bytes(gzip.compress(raw, mtime=0))
    write_json(output/f'{name}-receipt.json', dict(family=family, law=law, shard=shard, draws=len(rows),
                                                 raw_sha256=sha256(raw).hexdigest(), lock=registration))


def recover(source):
    registration = lock()
    expected = {(row['family'], row['law'], row['shard']) for row in matrix()}
    receipts, groups = {}, defaultdict(list)
    for file in source.rglob('*-receipt.json'):
        receipt = read_json(file)
        key = receipt['family'], receipt['law'], receipt['shard']
        if key not in expected or key in receipts or receipt['lock'] != registration:
            raise ValueError('diagnostic sources must match the exact registered roster')
        family, law, shard = key
        archive = file.with_name(f'{family}-{law}-{shard}.jsonl.gz')
        raw = gzip.decompress(archive.read_bytes())
        rows = [json.loads(line) for line in raw.splitlines()]
        ids = [(row['family'], row['law'], row['draw']) for row in rows]
        if (sha256(raw).hexdigest() != receipt['raw_sha256']
                or ids != roster(*key) or len(rows) != receipt['draws']):
            raise ValueError('diagnostic source bytes or draw identities differ from the registered receipt')
        receipts[key] = dict(receipt, gzip_sha256=file_hash(archive))
        groups[family, law].extend(rows)
    if receipts.keys() != expected:
        raise ValueError('diagnostic assembly requires every registered source')
    return groups, [receipts[key] for key in sorted(receipts)]


def bounds(values, floor, span):
    if not values:
        return None, None, None
    return ((mean(values)-floor)/span,
            (lower_mean(values, TAIL)-floor)/span,
            (1.-lower_mean([1.-value for value in values], TAIL)-floor)/span)


def estimates(offered, role, policy, floor, span):
    means, short, full = [], 0, 0
    losses = 0
    for attempt in offered:
        result = attempt['shadows'][role][policy]
        if len(result) != probe.TRIALS or any(not 0. <= value <= 1. or charge < 1 for value, charge, _ in result):
            raise ValueError('require all metered independent candidate and witness returns')
        if all(valid for _, _, valid in result):
            values = [value for value, _, _ in result]
            means.append(mean(values))
            losses += sum(value < floor for value in values)
            short += int(entry.gain_lower(values[:SHORT_TEST], floor) > 0.)
            full += int(entry.gain_lower(values, floor) > 0.)
    point, lower, upper = bounds(means, floor, span)
    return dict(valid=len(means), gain=point, gain_lower=lower, gain_upper=upper,
                short_positive=short, full_positive=full, raw_losses=losses)


def report(groups):
    output = []
    for (family, law), rows in sorted(groups.items()):
        floor = probe.design.FAMILIES[family].baseline
        span = probe.design.ceiling(family, law)-floor
        offered = [row['offered'] for row in rows if row['offered']]
        statuses = Counter(attempt['status'] for attempt in offered)
        screens = [attempt['screen'] for attempt in offered if attempt['screen'] is not None]
        ordinary = [[value for mode, value, _, valid in attempt['audit'] if mode == 'ordinary' and valid]
                    for attempt in offered]
        entry_means = [mean(values) for values in ordinary if values]
        paired = []
        for attempt in offered:
            pair = [attempt['shadows'][role]['candidate'] for role in probe.SHADOW_ROLES]
            if all(row[2] for table in pair for row in table):
                old, new = (mean(value for value, _, _ in table) for table in pair)
                paired.append((1.+old-new)/2.)
        gap = (2.*lower_mean(paired, TAIL)-1.)/span if paired else None
        for role, policy in product(probe.SHADOW_ROLES, ('candidate', 'witness')):
            summary = estimates(offered, role, policy, floor, span)
            output.append(dict(family=family, law=law, role=role, policy=policy, draws=len(rows), offered=len(offered),
                               approved=statuses['approved'], unresolved=statuses['gain_unresolved'],
                               original_screen_gain=(mean(screens)-floor)/span if screens else None,
                               original_audit_gain=(mean(entry_means)-floor)/span if entry_means else None,
                               original_ordinary_resets=sum(map(len, ordinary)),
                               candidate_remap_gap_lower=gap, **summary))
    return output


def verdict(rows):
    native = CASES[0][0]
    outcomes = {(row['role'], row['policy']): row for row in rows if row['family'] == native}
    old, new = (outcomes[(role, 'candidate')] for role in probe.SHADOW_ROLES)
    witness = outcomes['edited', 'witness']
    viable = witness['valid'] >= MIN_NATIVE_CANDIDATES and witness['gain_lower'] >= .80
    adequate = viable and witness['short_positive'] >= .80*witness['valid']
    measurable = min(old['valid'], new['valid']) >= MIN_NATIVE_CANDIDATES
    gap = new['candidate_remap_gap_lower']
    return dict(error=.05, per_test_tail=TAIL, native_candidates=old['offered'],
                native_witness_near_oracle=viable, short_gain_check_for_witness=adequate,
                native_candidate_quality_shortfall=adequate and measurable and old['gain_upper'] < .80,
                native_edit_transfer_shortfall=adequate and measurable and old['gain_lower'] >= .80
                and new['gain_upper'] < .80 and gap is not None and gap >= .05,
                native_gain_evidence_shortfall=adequate and measurable and min(old['gain_lower'], new['gain_lower']) >= .80
                and new['approved'] < .80 * new['offered'] and new['full_positive'] >= .80 * new['valid'])


def assemble(source, output):
    groups, receipts = recover(source)
    rows = report(groups)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output/'cells.csv', rows)
    write_csv(output/'source-receipts.csv', receipts)
    write_json(output/'verdict.json', verdict(rows))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('seal')
    commands.add_parser('matrix')
    engineer_cli = commands.add_parser('engineering')
    engineer_cli.add_argument('--output', type=Path, required=True)
    launch = commands.add_parser('generate')
    launch.add_argument('--family', required=True)
    launch.add_argument('--law', required=True)
    launch.add_argument('--shard', type=int, required=True)
    launch.add_argument('--output', type=Path, required=True)
    launch.add_argument('--workers', type=int, default=2)
    assemble_cli = commands.add_parser('assemble')
    assemble_cli.add_argument('--source', type=Path, required=True)
    assemble_cli.add_argument('--output', type=Path, required=True)
    options = vars(parser.parse_args())
    action = options.pop('command')
    if action == 'seal':
        write_json(LOCK, manifest())
    elif action == 'matrix':
        print(json.dumps(dict(include=matrix())))
    else:
        {'engineering': engineer, 'generate': generate, 'assemble': assemble}[action](**options)
