"""Authenticate the protected-confirmation diagnostic and independently replay its boundaries."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gzip
from hashlib import sha256
import json
from pathlib import Path

from confirmatory.study import read_json, write_csv, write_json
from wide_transfer import checked_representation_admission_study as study
from wide_transfer.verify_delayed_joint_reply_report import REPORT, authenticated_members


PREFIX = 'checked-representation-admission'


def signed_sources(sources, output):
    engineering = authenticated_members(sources[PREFIX+'-engineering'], ('engineering.json',))
    if engineering['engineering.json'] != (study.ROOT/study.ENGINEERING).read_bytes():
        raise ValueError('the hosted engineering fixture differs from its frozen shadow replays')

    roster = study.matrix()
    expected = {f"{PREFIX}-source-{row['family']}-{row['law']}-{row['shard']}" for row in roster}
    extras = set(sources) - expected - {PREFIX+'-engineering'}
    if extras or not expected <= sources.keys():
        raise ValueError('the workflow needs every registered scientific source and engineering')
    output.mkdir(parents=True, exist_ok=True)
    plan, receipts = {}, []
    for task in roster:
        family, law, shard = (task[key] for key in ('family', 'law', 'shard'))
        stem = f'{family}-{law}-{shard}'
        receipt_name, records_name = stem+'-receipt.json', stem+'.jsonl.gz'
        source = sources[f'{PREFIX}-source-{stem}']
        members = authenticated_members(source, (receipt_name, records_name))
        for name, payload in members.items():
            (output/name).write_bytes(payload)
        receipt = json.loads(members[receipt_name])
        receipts.append(dict(receipt, artifact=source['id'], archive_sha256=source['sha256'],
                             archive_bytes=source['bytes']))
        lines = gzip.decompress(members[records_name]).splitlines(keepends=True)
        for index, line in enumerate(lines):
            row = json.loads(line)
            if index in (0, len(lines)-1):
                plan.setdefault(line, set()).add('boundary')
            if row['draw'] == study.DRAWS[-1]:
                plan.setdefault(line, set()).add('last_identity')
            attempt = row['offered']
            if attempt and any(not valid or value < study.probe.design.FAMILIES[family].baseline
                               for shadow in attempt['shadows'].values()
                               for key in ('candidate', 'witness') for value, _, valid in shadow[key]):
                plan.setdefault(line, set()).add('shadow_loss_or_invalid_scope')
    return receipts, plan


def replay(line):
    row = json.loads(line)
    identity = row['family'], row['law'], row['draw']
    found = study.probe.observe(identity)
    replayed = (json.dumps(found, sort_keys=True, separators=(',', ':'), allow_nan=False)+'\n').encode()
    if replayed != line:
        raise ValueError(f'independent protected candidate confirmation differs for {identity}')
    return dict(family=identity[0], law=identity[1], draw=identity[2], byte_exact=True,
                signed_sha256=sha256(line).hexdigest(), replay_sha256=sha256(replayed).hexdigest())


def verify(sources, official, output, workers):
    source = output/'source'
    receipts, plan = signed_sources(sources, source)
    expected = authenticated_members(official, REPORT)
    study.assemble(source, output/'report')
    if any((output/'report'/name).read_bytes() != payload for name, payload in expected.items()):
        raise ValueError('the authenticated diagnostic sources assembled a different hosted report')
    print(f'{len(receipts)} authenticated scientific shards, {len(plan)} selected replays.', flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        checked = list(pool.map(replay, plan))
    rows = [dict(record, cohort=label) for line, record in zip(plan, checked, strict=True)
            for label in sorted(plan[line])]
    write_csv(output/'signed-sources.csv', receipts)
    write_csv(output/'independent-replays.csv', rows)
    result = dict(registration=study.lock(), report=official['id'], report_sha256=official['sha256'],
                  shards=len(receipts), matched_draws=sum(item['draws'] for item in receipts),
                  histories=len(checked), byte_exact=len(checked), replays=dict(Counter(row['cohort'] for row in rows)))
    write_json(output/'verification.json', result)
    print(result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sources', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    verify(read_json(args.sources), read_json(args.report), args.output, args.workers)
