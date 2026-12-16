"""Compare charging protected risk at admission and after an actual service failure."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import cache, partial
from itertools import product
from pathlib import Path
from random import Random

from confirmatory.study import write_csv
from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.exploration_gate_development import permits_exploration
from wide_transfer.guarded_transfer import OPERATIONAL
from wide_transfer.monitored_composition_transfer import TOTAL
from wide_transfer.paid_outcome_review import PayoffObserver
from wide_transfer.pressure_role_frontier import design_roles
from wide_transfer.recurrent_option_learning import checked_reset, control, propose
from wide_transfer.recurrent_option_online import ATTEMPTS, FIT_CHARGE
from wide_transfer.recurrent_pressure_admission_development import short_admission
from wide_transfer.recurrent_service_online import LeaseMonitor, PER_LEASE_RISK, SERVICE_RISK
from wide_transfer.relative_monitor_transfer import checked_return
from wide_transfer.reset_receipt_development import authenticated_pair
from wide_transfer.transport_learner import CheckedTrials


NAMESPACE = 'disclosed-recurrent-failure-budget'
DRAWS = range(1842700, 1842712)
METHODS = (('admissions', (PER_LEASE_RISK,) * ATTEMPTS, False),
           ('single_failure', (SERVICE_RISK,), True),
           ('repair_after_failure', (.04, 1. - (1. - SERVICE_RISK) / (1. - .04)), True))


@cache
def pressure(catalogue):
    ordinary = catalogue.mixtures[catalogue.names.index(catalogue.ordinary)]
    return design_roles(ordinary, catalogue.mixtures, catalogue.stratum_harm_upper)


def run(native, reference, seed, floor, score, _arm, *, limits, after_loss, build=propose, entry_reset=checked_reset):
    capability = native.pressure_capability()
    if not permits_exploration(native.interface, floor) or capability is None:
        return dict(refused=True, spent=native.spent)
    accounting = PayoffObserver(native)
    direct = CheckedTrials(native)
    protected = CheckedTrials(EvidenceEpisodes(native, native.read_before_action))
    horizon, reference = direct.interface.horizon, DeadlineController(reference)
    cap = horizon + 1
    baseline = control(reference, horizon, evidence=True)
    catalogue = capability.catalogue
    plan = pressure(catalogue)
    roles = Random(f'recurrent-online-role:{seed}')
    order = Random(f'recurrent-online-order:{seed}')
    modes = Random(f'recurrent-service-pressure:{seed}')
    timeline, release_probability = [(0, None)], [(0, 0.)]
    attempts, launches, monitored, alarms = [], [], [], []
    reset_receipts = []
    raw_losses, operational_losses = [], []
    active = None
    invalid = False
    while direct.spent + cap * (1 if active is None else 2) <= TOTAL:
        invalid |= native.pressure_capability() != capability
        if active is None:
            interval = len(raw_losses) if after_loss else len(attempts)
            if invalid or len(attempts) == ATTEMPTS or interval >= len(limits) or TOTAL-direct.spent < 100*cap:
                checked_return(direct, reference, floor, score, False)
                continue
            start = direct.spent
            seed_attempt = f'{seed}:{len(attempts)}'
            deadline = min(start+FIT_CHARGE, TOTAL-100*cap)
            proposals, status, fitting = build(native, reference, capability, deadline, seed_attempt, floor, score)
            proposed = proposals[0] if proposals and status == 'complete' else None
            if proposed is None:
                audit = dict(start=direct.spent, finish=direct.spent, status='proposal_missing' if status == 'complete' else status)
            else:
                active, audit = short_admission(native, protected, reference, capability, proposed, floor, score, seed_attempt,
                                                reset=entry_reset)
            attempts.append(dict(kind='repair' if attempts else 'initial', start=start, finish=direct.spent,
                                 fitted=fitting, audit=audit, rules=proposed[2] if proposed is not None else None,
                                 approved=active is not None))
            if active is None:
                invalid |= audit['status'] == 'mode_mismatch'
                checked_return(direct, reference, floor, score, False)
                continue
            proposal, policy, anchor, _ = active
            operating = min(OPERATIONAL, plan.operation_cap(limits[interval]))
            watch = LeaseMonitor(anchor, floor, True)
            timeline.append((direct.spent, proposal[2]))
            release_probability.append((direct.spent, operating))
            launches.append((direct.spent, len(attempts)-1, TOTAL))

        if direct.spent + 2*cap > TOTAL:
            break
        invalid |= native.pressure_capability() != capability
        cause = 'contract' if invalid else None
        if cause is None:
            started = direct.spent
            operational = roles.random() < operating
            mode = catalogue.ordinary if operational else modes.choices(catalogue.names, weights=plan.modes)[0]
            native.select_pressure_mode(mode)
            try:
                _, value, opponent, finished, receipts = authenticated_pair(native, protected, baseline, policy, mode,
                                                                            order.getrandbits(1), score, floor)
            finally:
                native.select_pressure_mode(catalogue.ordinary)
            reset_receipts.append((started, direct.spent, operational, mode, receipts))
            if finished is not None:
                monitored.append((started, finished, direct.spent, operational, value, opponent))
                if value < floor:
                    raw_losses.append(finished)
                    if operational:
                        operational_losses.append(finished)
                        invalid = True
            if not all(valid for _, valid in receipts):
                cause, invalid = 'mode_mismatch', True
            elif value < floor:
                cause = 'raw_loss'
            elif mode == catalogue.ordinary:
                cause = watch.alarm(value, opponent)
        if cause is not None:
            alarms.append((direct.spent, cause))
            timeline.append((direct.spent, None))
            release_probability.append((direct.spent, 0.))
            active = None

    if direct.spent > TOTAL or native.blocked or accounting.active or accounting.incomplete:
        raise ValueError('the development comparison must preserve the full interaction and payout envelope')
    return dict(refused=False, spent=direct.spent, timeline=timeline, attempts=attempts, alarms=alarms,
                raw_losses=raw_losses, operational_losses=operational_losses, monitored=monitored, service=launches,
                release_probability=release_probability, reset_receipts=reset_receipts,
                paid_losses=sum(item.reward < accounting.floor for item in accounting.paid))


def case(task):
    from wide_transfer.recurrent_residual_online_development import compare

    methods = [(name, dict(run=partial(run, limits=limits, after_loss=after_loss))) for name, limits, after_loss in METHODS]
    return list(compare(task, methods, NAMESPACE, metered=True))


def report(output, workers):
    from wide_transfer.recurrent_residual_development import PANELS

    tasks = [(index, family, law, draw) for index, panel in enumerate(PANELS)
             for family, spec in panel.FAMILIES.items() if spec.qualified
             for law, draw in product(panel.regimes(family), DRAWS)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = [row for batch in pool.map(case, tasks, chunksize=2) for row in batch]
    write_csv(output, rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=3)
    report(**vars(parser.parse_args()))
