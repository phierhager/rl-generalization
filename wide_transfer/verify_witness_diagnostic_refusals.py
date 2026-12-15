"""Recount refused cases from signed shards without rewriting the original report."""

import argparse
from collections import Counter
import csv
import gzip
import json
from pathlib import Path

from confirmatory.study import file_hash, read_json, write_csv, write_json
from wide_transfer import live_terminal_repair_study as inherited
from wide_transfer import witness_audit_boundary as study
from wide_transfer.verify_delayed_joint_reply_report import names


def recompile(verified, output):
    receipt = read_json(verified / 'verification.json')
    if receipt['registration'] != study.lock() or receipt['histories'] != receipt['byte_exact']:
        raise ValueError('require the original verified and independently replayed diagnostic')
    with (verified / 'signed-sources.csv').open(encoding='utf-8', newline='') as f:
        receipts = [row for row in csv.DictReader(f) if row['task'] == study.REFUSAL]
    expected = {(law, shard) for law in study.regimes(study.REFUSAL) for shard in range(study.SHARDS)}
    if len(receipts) != len(expected) or {(x['law'], int(x['shard'])) for x in receipts} != expected:
        raise ValueError('require every registered refusal shard once')

    all_refused = Counter()
    for record in receipts:
        law, shard = record['law'], int(record['shard'])
        path = verified / 'source' / names(study.REFUSAL, law, shard)[0]
        if file_hash(path) != record['sha256']:
            raise ValueError('refusal replay must read the authenticated source bytes')
        with gzip.open(path, 'rt', encoding='utf-8') as stream:
            rows = [json.loads(line) for line in stream]
        roster = study.roster(study.REFUSAL, law, shard)
        if [(row['family'], row['law'], row['draw']) for row in rows] != roster:
            raise ValueError('the refusal source must preserve the original roster')
        for row in rows:
            for arm, trace in row['arms'].items():
                if trace.get('supplied_witness', []) != []:
                    raise ValueError('a refused history must have no witness offer')
                all_refused[law, arm] += (trace.get('refused') is True and trace.get('spent') == 0)

    with (verified / 'report' / 'cells.csv').open(encoding='utf-8', newline='') as f:
        originals = {(row['law'], row['arm']): row for row in csv.DictReader(f) if row['family'] == study.REFUSAL}
    results = []
    summary = read_json(verified / 'report' / 'verdict.json')
    for (law, arm), count in sorted(all_refused.items()):
        signed = originals[law, arm]
        n = len(study.DRAWS)
        upper = inherited.upper_binomial(n - count, n, inherited.TAIL)
        results.append(dict(family=study.REFUSAL, law=law, arm=arm, draws=n, refused=count,
                            refusal_upper=upper, original_refused=int(signed['refused']),
                            original_refusal_upper=float(signed['refusal_upper'])))
    if len(results) != len(study.regimes(study.REFUSAL)) * len(study.ARMS):
        raise ValueError('require a corrected refusal count for every law and arm')
    for arm in study.ARMS:
        summary['arms'][arm]['refusal'] = all(row['refusal_upper'] <= .05 and row['refused'] == row['draws']
                                             for row in results if row['arm'] == arm)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / 'witness-audit-boundary-refusal-correction.csv', results)
    write_json(output / 'witness-audit-boundary-corrected-verdict.json', summary)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--verified', type=Path, required=True)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    recompile(args.verified, args.output)
