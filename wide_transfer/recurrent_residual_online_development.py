"""Test residual contextual fitting under the same metered risk-capped service."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import recurrent_service_online as online
from wide_transfer.monitored_composition_evaluation import live_at
from wide_transfer.recurrent_option_diagnostics import audit_charge
from wide_transfer.recurrent_residual_development import ARMS, PANELS, propose_with_edits
from wide_transfer.recurrent_service_evaluation import Evaluation
from wide_transfer.reset_role_evaluation import schedule
from wide_transfer.triggered_audit_panel import raw_return
from wide_transfer.triggered_audit_transfer import PHASES


NAMESPACE = 'disclosed-recurrent-residual-online'
DRAWS = range(1842540, 1842552)


def compare(task, variants, namespace, *, metered=False, panels=PANELS):
    panel_index, family, law, draw = task
    panel = panels[panel_index]
    eval_ = Evaluation(namespace, panel.FAMILIES, panel.regimes, panel.Episodes, panel.reference,
                       panel.witness, panel.enforced_floor, raw_return, panel.ceiling)
    seed = f'{namespace}:{family}:{draw}'
    switch, clocks = schedule(seed)
    reference = eval_.assess(family, law, seed)['value']
    width = panel.ceiling(family, law) - reference
    assessed = {None: dict(value=reference, harm=False)}
    for arm, overrides in variants:
        world = panel.Episodes(family, law, switch, f'training:{seed}')
        try:
            with patch.multiple(online, **overrides):
                receipt = online.run(world, panel.reference(world), seed, panel.enforced_floor(family, law),
                                     lambda trial: world.raw, online.ARMS[-1])
        finally:
            world.close()
        if receipt['refused'] or receipt['paid_losses']:
            raise ValueError('a disclosed protected fixture must preserve its independent reference floor')
        for phase, clock in zip(PHASES, clocks, strict=True):
            rules = live_at(receipt['timeline'], clock)
            if rules not in assessed:
                assessed[rules] = eval_.assess_ticket(family, law, seed, ('recurrent', rules))
            result = assessed[rules]
            operation = live_at(receipt['release_probability'], clock) if 'release_probability' in receipt else receipt['operation']
            attempts = [item for item in receipt['attempts'] if item['finish'] <= clock]
            losses = [time for time in receipt['operational_losses'] if time <= clock]
            costs = {}
            if metered:
                pairs = receipt['monitored']
                first_release = receipt['service'][0][0] if receipt['service'] else None
                costs = dict(completed_audit_charge=sum(audit_charge(item['audit'], pairs) for item in attempts),
                             first_release=first_release if first_release is not None and first_release <= clock else None,
                             service_requests=sum(finish <= clock for _, finish, *_ in pairs))
            yield dict(family=family, law=law, draw=draw, arm=arm, phase=phase, clock=clock, switch=switch,
                       active=rules is not None, operation=operation,
                       gain=operation * (result['value'] - reference) / width,
                       before_edit=live_at(receipt['timeline'], switch-1) is not None,
                       initial_approved=bool(attempts and attempts[0]['approved']),
                       repair_attempts=sum(item['kind'] == 'repair' for item in attempts),
                       repaired=sum(item['kind'] == 'repair' and item['approved'] for item in attempts),
                       raw_losses=sum(time <= clock for time in receipt['raw_losses']),
                       operational_losses=len(losses), fresh_loss=result['harm'],
                       fit_charge=sum(item['audit']['start']-item['start'] for item in attempts),
                       no_gain_watch=sum(time <= clock and cause == 'no_recent_gain'
                                         for time, cause in receipt['alarms']), **costs)


def materialize(task):
    builds = (online.propose, partial(propose_with_edits, incumbent=False), partial(propose_with_edits, incumbent=True))
    variants = [(arm, dict(propose=build)) for arm, build in zip(ARMS, builds, strict=True)]
    return list(compare(task, variants, NAMESPACE))


def report(output, workers):
    tasks = [(index, family, law, draw) for index, panel in enumerate(PANELS)
             for family, spec in panel.FAMILIES.items() if spec.qualified
             for law, draw in product(panel.regimes(family), DRAWS)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = [row for batch in pool.map(materialize, tasks, chunksize=2) for row in batch]
    write_csv(output, rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=3)
    report(**vars(parser.parse_args()))
