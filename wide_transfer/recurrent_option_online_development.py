"""Replay adaptive recurrent offers through blind edits on disclosed tasks."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer import lease_retention_panel as design
from wide_transfer.context_balanced_probes import protected_trial
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.guarded_transfer import OPERATIONAL
from wide_transfer.monitored_composition_evaluation import live_at
from wide_transfer.recurrent_option_learning import control
from wide_transfer.recurrent_option_online import run
from wide_transfer.reset_role_evaluation import schedule
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.triggered_audit_transfer import ASSESSMENT_RESETS, PHASES


DRAWS = range(1840400, 1840406)


def evaluate(family, law, seed, rules, panel=design):
    world = panel.Episodes(family, law, 0, f'online-option:assessment:{seed}')
    try:
        checked = CheckedTrials(world)
        horizon, floor = world.interface.horizon, world.baseline
        policy = control(DeadlineController(panel.reference(world)), horizon, rules)
        values = []
        for _ in range(ASSESSMENT_RESETS):
            protected_trial(checked, policy, floor, checked.spent + horizon + 1)
            values.append(world.raw)
        gain = OPERATIONAL * (mean(values) - floor) / (panel.ceiling(family, law) - floor)
        return gain, sum(value < floor for value in values)
    finally:
        world.close()


def case(identity, verify=None, late_renewal=False, overlap=False, compare_lower_bounds=True, panel=design):
    family, law, draw = identity
    seed = f'online-option:{family}:{draw}'
    switch, clocks = schedule(seed)
    world = panel.Episodes(family, law, switch, f'training:{seed}')
    try:
        operations = {} if verify is None else dict(verify=verify)
        ledger = run(world, panel.reference(world), seed, panel.enforced_floor(family, law), lambda trial: world.raw,
                     late_renewal=late_renewal, overlap=overlap, compare_lower_bounds=compare_lower_bounds, **operations)
    finally:
        world.close()
    if ledger['refused']:
        if ledger != dict(refused=True, spent=0):
            raise ValueError('unverified floors cannot admit projected counterfactual actions')
        return [dict(family=family, law=law, draw=draw, refused=True, spent=0)]
    values, rows = {}, []
    for phase, cutoff in zip(PHASES, clocks, strict=True):
        ticket = live_at(ledger['timeline'], cutoff)
        if ticket not in values:
            values[ticket] = evaluate(family, law, seed, ticket, panel) if ticket else (0., 0)
        current_gain, assessment_loss = values[ticket]
        events = [(time, cause) for time, cause in ledger['alarms'] if time <= cutoff]
        attempts = [attempt for attempt in ledger['attempts'] if attempt['finish'] <= cutoff]
        rows.append(dict(family=family, law=law, draw=draw, refused=False, phase=phase, spent=ledger['spent'],
                         initial_approved=bool(attempts and attempts[0]['approved']),
                         active_before_edit=live_at(ledger['timeline'], switch-1) is not None, currently_active=ticket is not None,
                         learned_global=bool(attempts and (attempts[0]['proposed'] or '').startswith('global')),
                         withdrew_before_edit=any(time < switch for time, _ in events),
                         withdrew_after_edit=any(time >= switch for time, _ in events),
                         false_stationary_alarm=law=='stationary' and bool(events), certified_gain=current_gain,
                         repairs=sum(item['kind']=='repair' and item['approved'] for item in attempts),
                         renewals=sum(item['kind'] in ('renewal', 'overlapping_renewal') and item['approved'] for item in attempts),
                         raw_losses=sum(time <= cutoff for time in ledger['raw_losses']),
                         operational_losses=sum(time <= cutoff for time in ledger['operational_losses']),
                         lifetime_paid_losses=ledger['paid_losses'], fresh_losses=assessment_loss,
                         fit_charge=sum(item['audit']['start']-item['start'] for item in attempts),
                         audit_charge=sum(item['finish']-item['audit']['start'] for item in attempts)))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    work = [(family, law, draw) for family, spec in design.FAMILIES.items()
            for law, draw in product(design.regimes(family), DRAWS if spec.qualified else DRAWS[:1])]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        records = [row for group in pool.map(case, work) for row in group]
    write_csv(args.output, records)
