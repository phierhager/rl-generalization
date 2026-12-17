"""Use two checked representations inside one unchanged live evidence budget."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from importlib import import_module
from itertools import product
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import archived_public_program_development as programs
from wide_transfer import live_block_exploration_development as exploration
from wide_transfer import live_irreversible_public_block_development as stages
from wide_transfer import live_promoted_command_field_development as numeric


build = numeric.build
CONTROL, ISOLATED, PORTFOLIO = ARMS = build.CHART, 'isolated_checked_representation', 'portfolio_checked_representation'
NAMESPACE = 'disclosed-live-checked-representation-portfolio'
DRAWS = range(2310550, 2310556)
PROGRAM_LAWS = 'objective', 'actions', 'observation', 'aliased', 'misdirected'


class Attempt(exploration.ProgramExploration, stages.ProgramOffers, numeric.Attempt):
    pass


def executable(candidate):
    if isinstance(candidate.base, stages.Policy):
        return stages.executable(candidate)
    return numeric.executable(candidate)


def restore(underlying, reference, horizon, rules, *, evidence=False):
    tag, mode, _ = rules[0][0]
    if tag == build.live.TAG and mode == stages.MODE:
        return stages.restore(underlying, reference, horizon, rules, evidence=evidence)
    return numeric.restore(underlying, reference, horizon, rules, evidence=evidence)


def collect(panel, identity, arm, method=Attempt, namespace=NAMESPACE):
    if arm == CONTROL:
        return build.collect(panel, identity, CONTROL, namespace)
    with patch.multiple(build, Attempt=method, executable=executable, restore=restore):
        return build.collect(panel, identity, arm, namespace)


def evaluate(case):
    name, family, kind, draw, stage_design = case
    panel = import_module(name)
    law = 'observation' if kind.startswith('move_digit') else kind
    identity = family, law, draw
    with numeric.disclosed_readout_edit(panel, family, kind):
        header, control = collect(panel, identity, CONTROL)
        expected, isolated = collect(panel, identity, ISOLATED, exploration.Attempt if stage_design else numeric.Attempt)
        matched, portfolio = collect(panel, identity, PORTFOLIO)
    if header != expected or header != matched:
        raise ValueError('representation choices must share edit, protection and assessment clocks')
    result = dict(header, arms={CONTROL: control, ISOLATED: isolated, PORTFOLIO: portfolio})
    rows = build.service.trace_receipts(result)
    for row in rows:
        row.update(kind=kind, disclosed_program_family=stage_design)
        if row['refused']:
            continue
        arm = result['arms'][row['arm']]
        events = arm['binding_events']
        checked = ('promoted_nominated', 'block_nomination')
        starts = [{event['start'] for event in events if event.get(field)} for field in checked]
        approved = [[trial for trial in arm['trials'] if trial['start'] in times and trial['approval']]
                    for times in starts]
        fresh = [sum(trial['start'] >= result['switch'] and bool(trial['repair_challenges']) for trial in records)
                 for records in approved]
        row.update(promoted_fits=sum(bool(event.get('promoted_fitted')) for event in events),
                   program_fits=sum(bool(event.get('block_offered')) for event in events),
                   shared_program_resets=sum(event.get('shared_program_resets', 0) for event in events),
                   fresh_promoted=fresh[0], fresh_program=fresh[1], cumulative=arm['cumulative_gain'],
                   exposed=arm['exposed'], assessment_loss=any(score['raw_loss'] for score in arm['scores'].values()))
    return rows


def cases(draws):
    for (family, panel), law, draw in product(programs.PANELS.items(), PROGRAM_LAWS, draws):
        yield panel.__name__, family, law, draw, True
    for family, law, draw in product(numeric.coordinates.STRIDES, numeric.KINDS, draws):
        yield numeric.coordinates.prior.FAMILIES[family].__name__, family, law, draw, False
    panel = stages.blocks.credit.panel
    for law in panel.regimes(panel.REFUSAL):
        yield panel.__name__, panel.REFUSAL, law, draws[0], True


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for group in pool.map(evaluate, cases(DRAWS[:1] if args.smoke else DRAWS))
                                for row in group])
