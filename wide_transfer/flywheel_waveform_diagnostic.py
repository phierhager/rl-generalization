"""Recover the waveform shapes behind the held-out flywheel timing results."""

import argparse
from collections import Counter, defaultdict
from csv import DictReader
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer import cyclic_archive_external_panel as study
from wide_transfer.cyclic_archive_external_evaluation import ARMS, EARLY
from wide_transfer.observable_cycle_archive_diagnostic import source_rows
from wide_transfer.observable_cycle_feedback import TAG
from wide_transfer.recurrent_context_transfer_evaluation import EARLY_WINDOW
from wide_transfer.scope_monitor_tasks import KEEP


def waveform(attempt):
    ((tag, period, _, observed), values), = attempt['rules']
    if tag != TAG or not observed or period != len(values):
        raise ValueError('a released waveform must use observed phases')
    return tuple(values)


def analyze(row):
    original = waveform(row['arms'][ARMS[0]]['receipt']['attempts'][0])
    rotations = {original[offset:]+original[:offset] for offset in range(len(original))}
    cutoff = row['switch']+EARLY_WINDOW-1
    baseline, span = row['baseline']['value'], row['ceiling']-row['baseline']['value']
    for arm in ARMS:
        ledger = row['arms'][arm]
        admitted = [item for item in ledger['receipt']['attempts'] if item['approved'] and item['finish'] <= row['clocks'][-1]]
        initial, *later = admitted
        if waveform(initial) != original or initial['finish'] >= row['switch']:
            raise ValueError('the comparison requires the same released pre-edit waveform in all arms')
        repairs = [item for item in later if item['start'] >= row['switch']]
        if not repairs or not ledger['scores']['final']['active']:
            raise ValueError('the verified flywheel dynamics outcomes require final live repairs')
        final = waveform(repairs[-1])
        archived = repairs[-1]['fitted'].get('reused_waveform', False)
        if archived and final not in rotations:
            raise ValueError('a reused flywheel waveform must be a rotation of the original')
        early, late = (ledger['scores'][phase]['offered_value'] for phase in (EARLY, 'final'))
        yield dict(draw=row['draw'], arm=arm, initial_idle=original.count(KEEP), final_idle=final.count(KEEP),
                   exact_rotation=final in rotations, archived=archived, timely=repairs[0]['finish'] <= cutoff,
                   delay=repairs[0]['finish']-row['switch'], early_gain=(early-baseline)/span, final_gain=(late-baseline)/span)


def summarize(evidence):
    groups = defaultdict(list)
    for row in evidence:
        groups[row['initial_idle'], row['arm']].append(row)
    for arm in ARMS:
        draws = sorted(row['draw'] for (_, label), rows in groups.items() if label == arm for row in rows)
        if draws != list(study.DRAWS):
            raise ValueError('the retrospective comparison requires all registered dynamics draws')
    return [dict(initial_idle_slots=idle, arm=arm, draws=len(rows), timely=sum(row['timely'] for row in rows),
                 matched_rotations=sum(row['exact_rotation'] for row in rows), marked_archive=sum(row['archived'] for row in rows),
                 final_idle_slots=dict(sorted(Counter(row['final_idle'] for row in rows).items())),
                 mean_delay=mean(row['delay'] for row in rows), early_gain=mean(row['early_gain'] for row in rows),
                 final_gain=mean(row['final_gain'] for row in rows)) for (idle, arm), rows in sorted(groups.items())]


def report(archives, receipts, output):
    with receipts.open(newline='', encoding='utf-8') as stream:
        sources = [row for row in DictReader(stream) if row['family'] == study.ROTOR and row['engineering'] == 'False']
    ordered = sorted(sources, key=lambda row: int(row['shard']))
    if [int(row['shard']) for row in ordered] != list(range(study.SHARDS[study.ROTOR])):
        raise ValueError('provide the signed receipts for every original flywheel shard')
    signature = study.lock()
    evidence = (record for index, source in enumerate(ordered)
                for row in source_rows(archives, source, index, signature, registration=study, family=study.ROTOR)
                if row['regime'] == 'dynamics' for record in analyze(row))
    write_csv(output, summarize(evidence))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ('archives', 'receipts', 'output'):
        parser.add_argument(f'--{field}', type=Path, required=True)
    arguments = parser.parse_args()
    report(arguments.archives, arguments.receipts, arguments.output)
