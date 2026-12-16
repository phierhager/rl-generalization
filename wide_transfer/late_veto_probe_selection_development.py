"""Choose protected experiments by their evidence about the specific late decision."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer import allocated_repair_panel as design
from wide_transfer.allocated_repair import ARMS
from wide_transfer.feedback_composition import followup_program
from wide_transfer.late_veto_learning_development import FIT_RESETS, METHODS as PROBE, VALIDATION_RESETS, assess, cases, observations
from wide_transfer.late_veto_stopping_development import compare
from wide_transfer.monitored_composition_evaluation import live_at


METHODS = ('given_challenge', 'balanced_modes', 'adaptive_any_loss', 'adaptive_late_loss')
MENUS = ('with_relevant_mode', 'without_relevant_mode')
LAW, EXPLORATION_VISITS = 'misdirected', 8


def select(streams, seed, method):
    """Form a metered transcript using mode-local observations in their original order."""
    modes = tuple(streams)
    trials, raw, late = Counter(), Counter(), Counter()
    losses = defaultdict(Counter)
    first_late = None
    rng = Random(f'probe-mode-order:{seed}')
    block = list(modes)
    for visit in range(FIT_RESETS):
        if visit % len(block) == 0:
            rng.shuffle(block)
        exploration = visit < EXPLORATION_VISITS * len(block) or visit % 4 == 0
        if method == METHODS[0]:
            mode = 'advertised'
        elif method == METHODS[1] or exploration:
            mode = block[visit % len(block)]
        else:
            values = late if method == METHODS[-1] else raw
            mode = max(block, key=lambda token: (1. + values[token]) / (4. + trials[token]))
        samples, _ = streams[mode]
        _, time, harm = samples[trials[mode]]
        trials[mode] += 1
        raw[mode] += harm
        if harm and time is not None:
            late[mode] += 1
            losses[mode][time] += 1
            if first_late is None:
                first_late = visit + 1
    charge = sum(streams[mode][1][count - 1] for mode, count in trials.items())
    times = Counter()
    for events in losses.values():
        times.update(events)
    time = max(sorted(times), key=times.get) if times else None
    receipt = dict(fit_interactions=charge, observed_raw_losses=sum(raw.values()), observed_late_losses=sum(late.values()),
                   first_late=first_late, nominated=None, validation_mode=None, alternative_visits=trials['alternative'])
    if time is not None and times[time] >= 3:
        mode = max((token for token in modes if trials[token]), key=lambda token: losses[token][time] / trials[token])
        receipt.update(nominated=time, validation_mode=mode)
    return receipt


def evaluate(source):
    family, draw = source['family'], source['draw']
    ledger = source['arms'][ARMS[-1]]
    repair, clock = ledger['repair'], source['clocks'][-1]
    if not (repair and repair['approved'] and source['switch'] <= repair['start'] <= repair['finish'] <= clock):
        return []
    lease = live_at(ledger['timeline'], repair['finish'])
    if lease is None or not followup_program(lease[0]) or len(lease[0][1][-1]) != 2:
        return []
    task = design.MECHANISMS[family]
    seed = f'late-veto-probe-selection:{family}:{draw}'
    width = source['ceiling'] - source['baseline']['value']
    outputs, assessments = [], {}
    for menu in MENUS:
        alternative = (task.ordinary[0], task.aligned[1] if menu == MENUS[0] else task.ordinary[1])
        rates = dict(ordinary=task.ordinary, advertised=(task.aligned[0], task.ordinary[1]), alternative=alternative)
        if menu == MENUS[-1]:
            rates['alternative'] = (.5 * (task.ordinary[0] + task.aligned[0]), task.ordinary[1])
        streams = {}
        for mode, pressure in rates.items():
            costs = []
            samples, _ = observations(family, LAW, lease, f'fit:{seed}:{mode}', FIT_RESETS, PROBE[0],
                                      charges=costs, rates=pressure)
            streams[mode] = samples, costs
        checks = {}
        for method in METHODS:
            receipt = select(streams, seed, method)
            time, mode = receipt['nominated'], receipt['validation_mode']
            approved = None
            if time is not None:
                if (time, mode) not in checks:
                    cost_old, cost_new = [], []
                    check_seed = f'check:{seed}:{mode}'
                    old, _ = observations(family, LAW, lease, check_seed, VALIDATION_RESETS, PROBE[0],
                                          charges=cost_old, rates=rates[mode])
                    new, _ = observations(family, LAW, lease, check_seed, VALIDATION_RESETS, PROBE[0],
                                          veto=time, charges=cost_new, rates=rates[mode])
                    accept, pairs, avoided, induced = compare(old, new, stopped=True)
                    checks[time, mode] = dict(validated=time if accept else None, check_pairs=pairs,
                                             check_interactions=cost_old[pairs - 1] + cost_new[pairs - 1],
                                             avoided=avoided, induced=induced)
                receipt.update(checks[time, mode])
                approved = receipt['validated']
            for law in ('dynamics', LAW):
                if (law, approved) not in assessments:
                    assessments[law, approved] = assess(family, lease, seed, law, width, approved)
                outputs.append(dict(family=family, draw=draw, menu=menu, method=method, law=law, approved=approved,
                                    **receipt, **assessments[law, approved]))
    return outputs


def report(source, output):
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows = [row for batch in pool.map(evaluate, cases(source, cohort=23), chunksize=1) for row in batch]
    groups, cells = defaultdict(list), []
    for row in rows:
        groups[row['family'], row['menu'], row['method'], row['law']].append(row)
    for (family, menu, method, law), sample in groups.items():
        cells.append(dict(family=family, menu=menu, method=method, law=law, draws=len(sample),
                          discovered=sum(row['nominated'] is not None for row in sample),
                          validated=sum(row['approved'] is not None for row in sample),
                          mean_alternative_visits=mean(row['alternative_visits'] for row in sample),
                          fitted_raw_losses=sum(row['observed_raw_losses'] for row in sample),
                          fitted_late_losses=sum(row['observed_late_losses'] for row in sample),
                          mean_interactions=mean(row['fit_interactions'] + row.get('check_interactions', 0) for row in sample),
                          oracle_share=mean(row['oracle_share'] for row in sample),
                          raw_episode_harm=mean(row['episode_harm'] for row in sample),
                          forced_repair_losses=sum(row['forced_repair_losses'] for row in sample)))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / 'draws.csv', rows)
    write_csv(output / 'cells.csv', cells)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    report(**vars(parser.parse_args()))
