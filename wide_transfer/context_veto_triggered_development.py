"""Compare pressure evidence from all resets and only the shared disagreement prefix."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from random import Random

from confirmatory.study import read_json, write_csv
from wide_transfer import context_repair_panel as design
from wide_transfer.context_repair import ARMS, context_ticket
from wide_transfer.context_repair_diagnostics import registered_cases
from wide_transfer.context_veto_development import CHECK_RESETS, FIT_RESETS, LAWS, stream
from wide_transfer.history_repair_study import tuples
from wide_transfer.monitored_composition_evaluation import live_at
from wide_transfer.repeated_veto import nominate
from wide_transfer.repeated_veto_reentry_development import SHARDS, measure
from wide_transfer.repetition_assay import decision


OFFSET = 38
RESETS = 2 * CHECK_RESETS
BACKGROUND_RATES = (0., .25, .60)


def compare(trials, background, conditional):
    incumbent_losses = replacement_losses = exposed = spent = neutral_losses = 0
    for count, (alternative, reached, loss, charge, background_coin) in enumerate(trials, 1):
        spent += charge
        exposed += reached
        harmful = loss or (not reached and background_coin < background)
        neutral_losses += harmful and not reached
        if reached or not conditional:
            incumbent_losses += harmful and not alternative
            replacement_losses += harmful and alternative
        result = decision(incumbent_losses, replacement_losses, len(trials) - count)
        if result is not None:
            return dict(confirmed=result, validation_resets=count, validation_interactions=spent,
                        triggered=exposed, neutral_losses=neutral_losses,
                        incumbent_losses=incumbent_losses, replacement_losses=replacement_losses)


def evaluate(row):
    family, law, draw = (row[key] for key in ('family', 'regime', 'draw'))
    ledger = row['arms'][ARMS[-1]]
    ticket = tuples(live_at(ledger['timeline'], row['clocks'][-1]))
    if not context_ticket(ticket) or not ticket[2] or ledger['repair']['start'] < row['switch']:
        return []
    seed = f'triggered-veto-validation:{family}:{law}:{draw}'
    fit = stream(family, law, f'fit:{seed}', ticket, 'response_pressure', FIT_RESETS)
    veto = nominate(fit)
    if veto is None:
        return []
    arms = [measure(family, law, f'check:{seed}', ticket, 'response_pressure', RESETS, veto, method)
            for method in ('original', 'withdraw')]
    assignment, nuisance = Random(f'role:{seed}'), Random(f'background:{seed}')
    trials, previous = [], (0, 0)
    for pair in zip(*arms, strict=True):
        if pair[0]['reached'] != pair[1]['reached']:
            raise ValueError('a policy change must preserve reachability of the first changed decision')
        if not pair[0]['reached'] and pair[0]['raw'] != pair[1]['raw']:
            raise ValueError('when the two policies agree throughout, their matched outcomes must agree')
        candidate = assignment.getrandbits(1)
        response = pair[candidate]
        charge = response['cost'] - previous[candidate]
        previous = tuple(item['cost'] for item in pair)
        # Only the chosen continuation is visible and charged in either test arm.
        trials.append((candidate, response['reached'], response['harm'], charge, nuisance.random()))
    return [dict(family=family, law=law, draw=draw, rule=veto, fit_interactions=fit[-1][0],
                 off_trigger_loss_rate=rate, conditional=conditional, **compare(trials, rate, conditional))
            for rate in BACKGROUND_RATES for conditional in (False, True)]


def examine(job):
    family, shard, _artifact = job
    target = design.DRAWS[shard + OFFSET * design.SHARDS[family]]
    return [result for row in registered_cases(design, ARMS, *job) if row['regime'] in LAWS and row['draw'] == target
            for result in evaluate(row)]


def report(cache, output, workers):
    sources = read_json(cache)
    jobs = [(family, shard, sources[f'context-repair-shard-{family}-{shard}'])
            for family, task in design.FAMILIES.items() if task.qualified for shard in range(SHARDS)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = [row for batch in pool.map(examine, jobs, chunksize=1) for row in batch]
    write_csv(output, rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--workers', default=2, type=int)
    report(**vars(parser.parse_args()))
