"""Compare fitting-loss precision and coverage in a protected veto assay."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product, repeat
from pathlib import Path
from statistics import mean

from confirmatory.study import read_json, write_csv
from wide_transfer import context_repair_panel as design
from wide_transfer.context_repair import ARMS, context_ticket
from wide_transfer.context_repair_diagnostics import registered_cases
from wide_transfer.context_veto_development import CHECK_RESETS, FIT_RESETS, LAWS, stream
from wide_transfer.guarded_transfer import OPERATIONAL
from wide_transfer.history_repair_study import tuples
from wide_transfer.monitored_composition_evaluation import live_at
from wide_transfer.repeated_veto import matches, nominate
from wide_transfer.repeated_veto_reentry_development import ASSESS_RESETS, SHARDS, confirmation, measure


OFFSET, COMPOSITION_OFFSET = 41, 40
MINIMUM_RELATIVE_COVERAGE = .90


def counts(trials, rule):
    selected = [harm for _, _, signatures, harm in trials if any(matches(signature, rule) for signature in signatures)]
    harmful = sum(selected)
    return harmful, len(selected) - harmful


def coverage_rule(trials):
    forms = {variation for _, _, signatures, harm in trials if harm for remaining, lag, repeated in signatures
             for variation in product((remaining,), (None, lag), (None, repeated))}
    scored = {rule: counts(trials, rule) for rule in forms}
    greatest = max((positives for positives, _ in scored.values()), default=0)
    if greatest < 3:
        return None
    eligible = [(negatives, -positives, repr(rule), rule) for rule, (positives, negatives) in scored.items()
                if positives >= max(3, MINIMUM_RELATIVE_COVERAGE * greatest)]
    return min(eligible)[-1]


def evaluate(row, composition):
    family, law, draw = (row[key] for key in ('family', 'regime', 'draw'))
    ledger = row['arms'][ARMS[-1]]
    ticket = tuples(live_at(ledger['timeline'], row['clocks'][-1]))
    if not context_ticket(ticket) or not ticket[2] or ledger['repair']['start'] < row['switch']:
        return []
    seed = f'veto-loss-coverage:{family}:{law}:{draw}'
    fit = stream(family, law, f'fit:{seed}', ticket, 'response_pressure', FIT_RESETS)
    rules = {'precision': nominate(fit), 'coverage': coverage_rule(fit)}
    if rules['precision'] is None:
        return []
    policies = [(name, rule, 'withdraw') for name, rule in rules.items()]
    if composition:
        policies.extend((f'{name}_recheck', rule, 'recheck') for name, rule in rules.items())
    check_seed = f'check:{seed}'
    original = measure(family, law, check_seed, ticket, 'response_pressure', CHECK_RESETS, None, 'original')
    results, checked, assessed = [], {}, {}
    for variant, rule, continuation in policies:
        check = rule, continuation
        if check not in checked:
            revised = measure(family, law, check_seed, ticket, 'response_pressure', CHECK_RESETS, rule, continuation)
            checked[check] = confirmation(original, revised)
        passed, pairs, avoided, induced, cost = checked[check]
        policy_rule = rule if passed else None
        assessed_policy = continuation if passed else 'original'
        positive, negative = counts(fit, rule)
        for condition, mode in (('dynamics', 'ordinary'), (law, 'ordinary'), (law, 'response_pressure')):
            key = condition, mode, policy_rule, assessed_policy
            if key not in assessed:
                assessed[key] = measure(family, condition, f'assess:{seed}:{condition}:{mode}', ticket, mode,
                                        ASSESS_RESETS, policy_rule, assessed_policy)
            outcome = assessed[key]
            floor = row['baseline']['value']
            width = row['ceiling'] - floor
            results.append(dict(family=family, fit_law=law, draw=draw, assessment_law=condition, mode=mode,
                                arm=variant, rule=rule, confirmed=passed, fit_positive=positive, fit_negative=negative,
                                validation_pairs=pairs, avoided=avoided, induced=induced, charged=cost + fit[-1][0],
                                trials=len(outcome), harms=sum(item['harm'] for item in outcome),
                                oracle_gain_share=OPERATIONAL * (mean(item['raw'] for item in outcome) - floor) / width))
    return results


def examine(job, composition):
    family, shard, _artifact = job
    offset = COMPOSITION_OFFSET if composition else OFFSET
    target = design.DRAWS[shard + offset * design.SHARDS[family]]
    return [result for row in registered_cases(design, ARMS, *job) if row['regime'] in LAWS and row['draw'] == target
            for result in evaluate(row, composition)]


def report(cache, output, workers, composition):
    sources = read_json(cache)
    jobs = [(family, shard, sources[f'context-repair-shard-{family}-{shard}'])
            for family, task in design.FAMILIES.items() if task.qualified for shard in range(SHARDS)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = [row for batch in pool.map(examine, jobs, repeat(composition), chunksize=1) for row in batch]
    write_csv(output, rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--workers', default=2, type=int)
    parser.add_argument('--composition', action='store_true')
    report(**vars(parser.parse_args()))
