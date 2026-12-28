"""Locate the timing of cumulative losses in the signed context-repair histories."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from confirmatory.study import read_json, write_csv
from wide_transfer import context_repair_panel as design
from wide_transfer.context_repair import ARMS, context_ticket
from wide_transfer.context_repair_diagnostics import registered_cases
from wide_transfer.context_repair_study import matrix
from wide_transfer.monitored_composition_evaluation import live_at
from wide_transfer.triggered_audit_transfer import PHASES


STAGES = ('before_edit', 'incumbent_after_edit', 'recertified')


def classify(ledger, losses, switch, clock):
    stages = set()
    leases = set()
    for finish in losses:
        if finish > clock:
            continue
        policy = live_at(ledger['timeline'], finish - 1)
        if policy is None:
            raise ValueError('a recorded raw candidate loss needs a live policy at the outcome')
        repaired = context_ticket(policy)
        if repaired in leases:
            raise ValueError('a live lease must end on its first raw loss')
        leases.add(repaired)
        if finish < switch:
            stages.add(STAGES[0])
        elif repaired:
            stages.add(STAGES[2])
        else:
            stages.add(STAGES[1])
    return stages, leases


def read_shard(work):
    counts, draw_ids = defaultdict(Counter), defaultdict(set)
    for row in registered_cases(design, ARMS, *work):
        law, switch = row['regime'], row['switch']
        baseline = row['baseline']['value']
        width = row['ceiling'] - baseline
        draw_ids[law].add(row['draw'])
        for arm, ledger in row['arms'].items():
            live = set(ledger['live_losses'])
            if not live <= set(ledger['raw_losses']):
                raise ValueError('operational losses must be drawn from observed losses')
            for phase, clock in zip(PHASES, row['clocks'], strict=True):
                count = counts[law, arm, phase]
                raw, leases = classify(ledger, ledger['raw_losses'], switch, clock)
                operational, _ = classify(ledger, live, switch, clock)
                count.update(raw_any=bool(raw), operational_any=bool(operational),
                             paid=ledger['paid'], raw_initial_lease=False in leases, raw_repaired_lease=True in leases,
                             harmful_withdrawal=any(finish <= clock and loss
                                                    for _, finish, _, _, loss in ledger['scope_exits']))
                offered = ledger['scores'][phase]['offered_value']
                repaired = context_ticket(live_at(ledger['timeline'], clock))
                key = 'repaired_gain_total' if repaired else 'initial_gain_total'
                count[key] += (offered - baseline) / width
                for name, stages in (('raw', raw), ('operational', operational)):
                    count.update({f'{name}_{stage}': stage in stages for stage in STAGES})
    return work[0], counts, draw_ids


def report(cache, output, workers):
    assets = read_json(cache)
    work = [(row['family'], row['shard'], assets[f'context-repair-shard-{row["family"]}-{row["shard"]}'])
            for row in matrix(design)['include'] if design.FAMILIES[row['family']].qualified]
    totals, rosters = defaultdict(Counter), defaultdict(set)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for family, counts, draws in pool.map(read_shard, work):
            for law, ids in draws.items():
                previous = rosters[family, law]
                if previous & ids:
                    raise ValueError('signed loss histories repeated a registered draw')
                previous.update(ids)
            for cell, summary in counts.items():
                totals[family, *cell].update(summary)
    if any(ids != set(design.DRAWS) for ids in rosters.values()):
        raise ValueError('loss attribution requires the complete registered rosters')
    cells = [dict(family=family, regime=law, arm=arm, phase=phase, draws=len(rosters[family, law]), **counts)
             for (family, law, arm, phase), counts in sorted(totals.items())]
    write_csv(output, cells)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--workers', default=2, type=int)
    report(**vars(parser.parse_args()))
