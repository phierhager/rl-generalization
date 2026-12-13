"""Enumerate the decision value of readout summaries in the registered report task."""

import argparse
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import product
from pathlib import Path

from confirmatory.study import write_csv
from wide_transfer import combined_external_panel as protected
from wide_transfer.guarded_transfer import OPERATIONAL
from wide_transfer.recurrent_failure_budget_development import pressure
from wide_transfer.recurrent_screen_evaluation import INTERVALS
from wide_transfer.repeated_readout_external_tasks import SourceCorrelatedReports


TASK = SourceCorrelatedReports
ACCURACY = Fraction(str(TASK.accuracy))
CREDIT = Fraction('0.992')
SUMMARIES = ('last_reading', 'plurality_of_public_codes', 'unweighted_bit_majority', 'counts_by_source_flag', 'full_history')


def report_sequences(label, marked_first, shared):
    count = len(TASK.queries)
    marked = range(3) if marked_first else range(count-3, count)
    sources = tuple(marked.start if shared and index in marked else index for index in range(count))
    unique = tuple(dict.fromkeys(sources))
    for readings in product((0, 1), repeat=len(unique)):
        values = dict(zip(unique, readings, strict=True))
        weight = Fraction(1)
        for value in readings:
            weight *= ACCURACY if value == label else 1-ACCURACY
        sequence = tuple((index in marked, values[source]) for index, source in enumerate(sources))
        yield sequence, weight


def summaries(sequence):
    counts = Counter(sequence)
    latest = sequence[-1]
    plurality = max(counts, key=lambda code: (counts[code], code == latest))
    majority = 2*sum(value for _, value in sequence) > len(sequence)
    grouped = tuple(counts[marked, value] for marked, value in product((False, True), (0, 1)))
    return latest, plurality, majority, grouped, sequence


def compare(shared):
    tables = [defaultdict(lambda: [Fraction(0), Fraction(0)]) for _ in SUMMARIES]
    for label, marked_first in product((0, 1), (False, True)):
        for sequence, likelihood in report_sequences(label, marked_first, shared):
            for table, key in zip(tables, summaries(sequence), strict=True):
                table[key][label] += likelihood/4
    design = pressure(protected.capability(TASK).catalogue)
    initial, later = (min(OPERATIONAL, design.operation_cap(limit)) for limit in INTERVALS)
    rows = []
    for name, table in zip(SUMMARIES, tables, strict=True):
        if sum(map(sum, table.values())) != 1:
            raise ValueError('each summary must account for every possible supervised outcome')
        accuracy = sum(max(posterior) for posterior in table.values())
        gain = accuracy*CREDIT
        rows.append(dict(law='shared_error' if shared else 'independent_errors', summary=name,
                         exact_accuracy=str(accuracy), accuracy=float(accuracy), raw_gain=float(gain),
                         offered_initial=float(gain)*initial, offered_later=float(gain)*later))
    if rows[-2]['exact_accuracy'] != rows[-1]['exact_accuracy']:
        raise ValueError('source-specific counts should retain the full Bayes decision in the registered laws')
    return rows


def report(output):
    write_csv(output, [row for shared in (False, True) for row in compare(shared)])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    report(**vars(parser.parse_args()))
