"""Bound the gain available at an independently sampled early recovery time."""

import argparse
from collections import defaultdict
from itertools import chain, product
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer import recurrent_replication_panel as design
from wide_transfer.monitored_composition_evaluation import live_at
from wide_transfer.monitored_composition_transfer import RECOVERY
from wide_transfer.panel import REGIMES
from wide_transfer.recurrent_replication_diagnostics import original_records
from wide_transfer.recurrent_screen_evaluation import ARMS
from wide_transfer.reset_role_evaluation import paired_lower
from wide_transfer.study import ALPHA_GAIN


WINDOWS = (8192, 16_384, 24_576, RECOVERY)
TARGETS = (.80, .90)


def time_average(timeline, lower, upper):
    """Average a right-continuous allocation over a fixed interaction interval."""
    if lower >= upper or not timeline or timeline[0][0] != 0:
        raise ValueError('time attribution needs a complete service allocation and a positive recovery interval')
    total, previous = 0., lower
    share = live_at(timeline, lower)
    for time, following in timeline:
        if time <= lower:
            continue
        if time >= upper:
            break
        total += (time-previous)*share
        previous, share = time, following
    total += (upper-previous)*share
    return total/(upper-lower)


def chronology(row):
    family, law = row['family'], row['regime']
    if not design.FAMILIES[family].qualified or law not in REGIMES:
        return ()
    reference = row['baseline']['value']
    width = row['ceiling']-reference
    start = row['switch']
    return tuple(dict(family=family, law=law, draw=row['draw'], arm=arm, width=width, feasible=row['witness']['value']-reference,
                      available=[time_average(record['receipt']['release_probability'], start, start+window)
                                 for window in WINDOWS])
                 for arm, record in row['arms'].items())


def summarize(records, output):
    groups = defaultdict(dict)
    for record in records:
        key = record['family'], record['law'], record['arm']
        draw = record['draw']
        if (draw in groups[key] or len(record['available']) != len(WINDOWS)
                or any(not 0. <= share <= 1. for share in record['available'])
                or not 0. <= record['feasible'] <= record['width'] <= 1.):
            raise ValueError('each original draw must have bounded, unique early availability evidence')
        groups[key][draw] = record
    expected = {(family, law, arm) for family, spec in design.FAMILIES.items() if spec.qualified
                for law, arm in product(REGIMES, ARMS)}
    if groups.keys() != expected or any(draws.keys() != set(design.DRAWS) for draws in groups.values()):
        raise ValueError('early recovery uses the complete qualifying draw roster')

    tail = ALPHA_GAIN/(len(expected)*len(WINDOWS)*(2+len(TARGETS)))
    cells = []
    for (family, law, arm), draws in sorted(groups.items()):
        observations = [draws[draw] for draw in design.DRAWS]
        witness = [record['feasible'] for record in observations]
        witness_lower = paired_lower(witness, tail)
        for index, window in enumerate(WINDOWS):
            ceilings = [record['available'][index]*record['width'] for record in observations]
            upper = min(1., -paired_lower([-bound for bound in ceilings], tail))
            cell = dict(family=family, law=law, arm=arm, window=window, draws=len(observations),
                        mean_operation=mean(record['available'][index] for record in observations),
                        witness_gain_lower=witness_lower, uniform_gain_upper=upper,
                        oracle_fraction_upper=min(1., upper/witness_lower) if witness_lower > 0. else None)
            for target in TARGETS:
                contrast = paired_lower([target*earned-bound for earned, bound in zip(witness, ceilings, strict=True)], tail)
                suffix = round(100*target)
                cell.update({f'shortfall_{suffix}_lower': contrast, f'shortfall_{suffix}': witness_lower > 0. and contrast > 0.})
            cells.append(cell)
    write_csv(output, cells)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    options = parser.parse_args()
    summarize(chain.from_iterable(map(chronology, original_records(options.source))), options.output)
