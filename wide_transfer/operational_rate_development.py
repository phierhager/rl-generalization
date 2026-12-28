"""Reweight operational assignment on signed, role-blind trajectories."""
import argparse
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer import allocated_repair_panel as design
from wide_transfer.allocated_repair import ARMS
from wide_transfer.allocated_repair_study import matrix, roster
from wide_transfer.guarded_transfer import OPERATIONAL
from wide_transfer.monitored_composition_evaluation import live_at
from wide_transfer.monitored_stage_counts import verified_shard
from wide_transfer.predictable_roles import bound
from wide_transfer.study import ALPHA_HARM
from wide_transfer.triggered_audit_transfer import PHASES

LEVELS = tuple(round(i / 100, 2) for i in range(50, 96, 5))


def groups(source):
    seal = design.lock()
    result = defaultdict(list)
    for item in matrix(design)['include']:
        family, shard = item['family'], item['shard']
        if not design.FAMILIES[family].qualified:
            continue
        expected = set(roster(design, family, shard))
        _, rows = verified_shard(source / f'{family}-{shard}.jsonl.gz', seal)
        for row in rows:
            law, draw = row['regime'], row['draw']
            expected.remove((family, law, draw))
            arm = row['arms'][ARMS[-1]]
            repair = arm['repair']
            release = repair['finish'] if repair is not None and repair['approved'] else float('inf')
            reference = row['baseline']['value']
            width = row['ceiling'] - reference
            for phase, clock in zip(PHASES, row['clocks'], strict=True):
                losses = tuple(time >= release for time in arm['raw_losses'] if time <= clock)
                guarded = arm['scores'][phase]['guarded']
                result[family, law, phase].append((draw, losses, clock >= release and live_at(arm['timeline'], clock) is not None,
                                                  (guarded['value'] - reference) / width))
        if expected:
            raise ValueError('the diagnostic omitted original identities')
    return result


def report(source, output):
    keys = groups(source)
    default_tail = ALPHA_HARM / (7 * len(ARMS) * len(PHASES) * design.PANEL.qualifying)
    tail = default_tail / (2 * len(LEVELS))
    rows = []
    for (family, law, phase), sample in sorted(keys.items()):
        counts = [sum(any(after == part for after in losses) for _, losses, _, _ in sample) for part in (False, True)]
        for policy, rate in product(('constant', 'after_repair'), LEVELS):
            first = rate if policy == 'constant' else OPERATIONAL
            weights = first, rate
            raw = [tuple(weights[after] for after in losses) for _, losses, _, _ in sample]
            modeled = bound(raw, max(weights), 2, tail)
            original = bound(raw, max(weights), 2, default_tail)
            rows.append(dict(family=family, law=law, phase=phase, assignment=policy, rate=rate,
                             original_95_harm_bound=original.upper if rate == OPERATIONAL else None,
                             grid_harm_bound=modeled.upper, mean_harm=modeled.mean, before_repair_loss=counts[0],
                             after_repair_loss=counts[1], point_oracle_share=mean(weights[after] * gain for _, _, after, gain in sample)))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / 'assignment-grid.csv', rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    report(**vars(parser.parse_args()))
