"""Assess the budgeted shared option learner on all disclosed laws."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer import lease_retention_panel as design
from wide_transfer.absolute_lease_audit import certify, Observation
from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.guarded_transfer import OPERATIONAL
from wide_transfer.recurrent_option_learning import checked_reset, control, propose
from wide_transfer.transport_learner import CheckedTrials


DRAWS = range(1840370, 1840382)
FIT_LIMIT, AUDIT_LIMIT, LEASE, ASSESSED = 20_000, 12_288, 100, 128


def case(identity, *, build=propose, fit_limit=FIT_LIMIT, panel=design):
    family, law, draw = identity
    seed = f'{family}:{law}:{draw}'
    world = panel.Episodes(family, law, 0, f'budgeted-option:fit:{seed}')
    try:
        capability = world.pressure_capability()
        horizon, floor = world.interface.horizon, world.baseline
        width = panel.ceiling(family, law) - floor
        reference = DeadlineController(panel.reference(world))
        ranked, status, stages = build(world, reference, capability, fit_limit, seed, floor, lambda trial: world.raw)
        fit_charge = world.spent
        proposal = ranked[0] if ranked and status == 'complete' else None
    finally:
        world.close()
    audit = None
    if proposal is not None:
        _, name, rules = proposal
        world = panel.Episodes(family, law, 0, f'budgeted-option:audit:{seed}')
        try:
            checked = CheckedTrials(EvidenceEpisodes(world, world.read_before_action))
            policy = control(reference, horizon, rules, evidence=True)

            def collect(mode, _phase, _index):
                _, value, charge, verified = checked_reset(world, checked, policy, mode, floor, lambda trial: world.raw)
                return Observation(value, charge, verified)

            audit = certify(capability.catalogue, collect, baseline=floor, episode_cap=horizon + 1,
                            remaining=AUDIT_LIMIT, lease=LEASE, seed=seed, ordinary_reserve=32)
        finally:
            world.close()
    else:
        name, rules = 'reference', ()
    world = panel.Episodes(family, law, 0, f'budgeted-option:assess:{seed}')
    try:
        checked = CheckedTrials(EvidenceEpisodes(world, world.read_before_action))
        policy = control(reference, horizon, rules, evidence=True)
        values = [checked_reset(world, checked, policy, capability.catalogue.ordinary, floor, lambda trial: world.raw)[1]
                  for _ in range(ASSESSED)]
    finally:
        world.close()
    gain = OPERATIONAL * (mean(values) - floor) / width
    approved = audit is not None and audit.approved
    return dict(family=family, law=law, draw=draw, choice=name, proposal_charge=fit_charge,
                fit_status=status, audit_status=audit.status if audit else 'no_fit',
                audit_charge=audit.interactions if audit else 0, approved=approved, candidate_gain=gain,
                certified_gain=gain if approved else 0., raw_losses=sum(value < floor for value in values), **stages)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    options = parser.parse_args()
    work = [(family, law, draw) for family, spec in design.FAMILIES.items() if spec.qualified
            for law, draw in product(design.regimes(family), DRAWS)]
    with ProcessPoolExecutor(max_workers=options.workers) as pool:
        rows = list(pool.map(case, work))
    write_csv(options.output, rows)
