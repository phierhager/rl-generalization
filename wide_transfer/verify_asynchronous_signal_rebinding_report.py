"""Check the live rebinding archives, reproduce the report and replay loss histories."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import gzip
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, median

from confirmatory.study import read_json, write_csv, write_json
from wide_transfer import asynchronous_signal_rebinding_study as study
from wide_transfer import verify_delayed_joint_reply_report as verification


PREFIX = 'asynchronous-signal-rebinding'


def checked_lines(members, task, law, shard, seal, *, engineering=False):
    payload, receipt = verification.names(task, law, shard)
    roster = study.roster(task, law, shard, engineering=engineering)
    expected = dict(lock=seal, sha256=sha256(members[payload]).hexdigest(), draws=len(roster))
    if json.loads(members[receipt]) != expected:
        raise ValueError(f'invalid rebinding receipt for {payload}')
    lines = gzip.decompress(members[payload]).splitlines(keepends=True)
    for identity, line in zip(roster, lines, strict=True):
        row = json.loads(line)
        if ((row['task'], row['law'], row['draw']) != identity or row['family'] != task
                or set(row['arms']) != set(study.ARMS)):
            raise ValueError(f'rebinding roster mismatch in {payload}')
    return expected, lines


def plan(sources, output, seal):
    output.mkdir(parents=True, exist_ok=True)
    preview = study.matrix(1)
    engineering = f'{PREFIX}-engineering'
    scientific = {f"{PREFIX}-source-{job['task']}-{job['law']}-{job['shard']}": job for job in study.matrix()}
    if set(sources) != set(scientific) | {engineering}:
        raise ValueError('supply the full authenticated science and engineering roster')
    traces, receipts, timelines = [], [], defaultdict(list)
    members = [file for job in preview for file in verification.names(job['task'], job['law'], 0)]
    archive = verification.authenticated_members(sources[engineering], members)
    for job in preview:
        _, (line,) = checked_lines(archive, job['task'], job['law'], 0, seal, engineering=True)
        traces.append((('engineering',), line))
    for key, job in sorted(scientific.items()):
        entry = sources[key]
        task, law, shard = job['task'], job['law'], job['shard']
        archive = verification.authenticated_members(entry, verification.names(task, law, shard))
        receipt, lines = checked_lines(archive, task, law, shard, seal)
        receipts.append(dict(job, artifact=entry['id'], archive_sha256=entry['sha256'], bytes=entry['bytes'], **receipt))
        for name, payload in archive.items():
            (output / name).write_bytes(payload)
        for index, line in enumerate(lines):
            row = json.loads(line)
            outcomes = row['arms'].values()
            labels = []
            if index == 0 and shard in (0, study.SHARDS - 1):
                labels.append('science')
            if any(arm.get('any_raw_loss') or any(score['raw_loss'] for score in arm.get('scores', {}).values())
                   for arm in outcomes):
                labels.append('raw_loss')
            if any(any(cause == 'raw_loss' for _, cause in arm.get('alarms', ())) for arm in outcomes):
                labels.append('raw_loss_alarm')
            if any(arm.get('paid_loss') or arm.get('scope_failure') for arm in outcomes):
                labels.append('paid_or_scope_loss')
            if labels:
                traces.append((tuple(labels), line))
            if task != study.REFUSAL:
                for arm in row['arms']:
                    timelines[task, law, arm].append(timeline(row, arm))
    return receipts, traces, [times(*key, rows) for key, rows in sorted(timelines.items())]


def timeline(row, arm):
    switch, clocks = row['switch'], row['clocks']
    outcome = row['arms'][arm]
    _, repair = next(study.timed_repairs([row], arm), (None, None))
    alarm = next(((at - switch, cause) for at, cause in outcome['alarms'] if switch <= at <= clocks['final']), None)
    gain = {phase: score['gain'] for phase, score in outcome['scores'].items() if score['active']}
    return alarm, repair, gain, clocks['early'], switch


def times(task, law, arm, rows):
    alarms = [record for record, *_ in rows if record is not None]
    repairs = [(fit, early, switch) for _, fit, _, early, switch in rows if fit is not None]
    gains = [score for _, _, score, _, _ in rows]
    active = {phase: [score[phase] for score in gains if phase in score] for phase in ('early', 'sampled', 'final')}
    return dict(task=task, law=law, arm=arm, draws=len(rows), alarms=len(alarms),
                alarm_causes=json.dumps(Counter(cause for _, cause in alarms), sort_keys=True),
                median_alarm_delay=median(delay for delay, _ in alarms) if alarms else None,
                repairs=len(repairs), by_early=sum(fit['finish'] <= early for fit, early, _ in repairs),
                median_start_delay=median(fit['start'] - switch for fit, _, switch in repairs) if repairs else None,
                median_fit_charge=median(fit['fit_charge'] for fit, _, _ in repairs) if repairs else None,
                median_audit_charge=median(fit['audit_charge'] for fit, _, _ in repairs) if repairs else None,
                median_repair_delay=median(fit['finish'] - switch for fit, _, switch in repairs) if repairs else None,
                **{f'{phase}_active_gain': mean(values) if values else None for phase, values in active.items()})


def replay(group):
    labels, line = group
    expected = json.loads(line)
    identity = expected['task'], expected['law'], expected['draw']
    row = study.case(identity)
    payload = (json.dumps(row, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n').encode()
    diagnostics = verification.compare(json.loads(payload), expected)
    receipt = dict(task=identity[0], law=identity[1], draw=identity[2], signed_sha256=sha256(line).hexdigest(),
                   replay_sha256=sha256(payload).hexdigest(), byte_exact=line == payload,
                   diagnostic_deltas=len(diagnostics), largest_delta=max((value for _, value in diagnostics), default=0.))
    return [dict(receipt, cohort=label) for label in labels]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sources', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    hosted = read_json(args.report)
    report = verification.authenticated_members(hosted, verification.REPORT)
    source, assembled = args.output / 'source', args.output / 'report'
    with study.registration():
        seal = study.harness.seal()
        receipts, traces, timeline_rows = plan(read_json(args.sources), source, seal)
        study.harness.assemble(source, assembled)
    if any((assembled / file).read_bytes() != payload for file, payload in report.items()):
        raise ValueError('reconstructed scientific report differs from the hosted bytes')
    write_csv(args.output / 'signed-sources.csv', receipts)
    write_csv(args.output / 'timelines.csv', timeline_rows)
    print(f'Authenticated {len(receipts)} science shards. Replaying {len(traces)} selected histories.', flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as workers:
        checks = [row for entries in workers.map(replay, traces) for row in entries]
    write_csv(args.output / 'independent-replays.csv', checks)
    summary = dict(registration=seal, report=hosted['id'], report_sha256=hosted['sha256'], shards=len(receipts),
                   matched_draws=sum(row['draws'] for row in receipts), histories=len(traces),
                   byte_exact=len({row['signed_sha256'] for row in checks if row['byte_exact']}),
                   replays=dict(Counter(row['cohort'] for row in checks)))
    write_json(args.output / 'verification.json', summary)
    print(summary)


if __name__ == '__main__':
    main()
