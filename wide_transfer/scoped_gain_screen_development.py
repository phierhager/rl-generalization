"""Measure the entry cost of using one scoped return cohort for two gain checks."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import live_action_memory_external as design
from wide_transfer import observed_dynamics_service as challenge
from wide_transfer import observation_binding_development as binding
from wide_transfer import sequential_readout_entry as entry
from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.discovery_reset_scope_study import available_scope
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.live_action_memory_external_tasks import ENGRAVE, REFUSAL
from wide_transfer.reset_receipt_development import authenticated_reset
from wide_transfer.transport_learner import CheckedTrials


SEPARATE, SHARED = ARMS = 'separate_scoped_screen_and_ordinary_gain', 'shared_scoped_screen_and_gain'
DRAWS = range(2300964, 2300976)
PRESSURE_REPEATS = 16
EDIT_WINDOWS = ((40, 700), (900, 7300), (7350, 9000))
EDIT_NAMESPACE = 'engineering-objective-edit-during-scoped-gain-audit'


def scoped_gain(values, neutral_mass, floor):
    """Bound ordinary gain using an independently verified mass and nonnegative returns."""
    if not 0. < neutral_mass <= 1. or not 0. <= floor < 1. or any(not 0. <= value <= 1. for value in values):
        raise ValueError('require bounded scoped returns and a verified neutral reset probability')
    return entry.gain_lower([neutral_mass * value for value in values], floor)


def evaluate(identity, arm, *, switch=0):
    family, law, draw, candidate = identity
    seed = f'engineering-scoped-gain-screen:{family}:{law}:{draw}:{candidate}'
    world = design.Episodes(family, law, switch, seed)
    try:
        capability = world.pressure_capability()
        base = dict(family=family, law=law, draw=draw, candidate=candidate, arm=arm)
        if capability is None or not world.interface.can_preserve_retreat or not available_scope(capability.catalogue):
            return dict(base, status='scope_unavailable', approved=False, charge=world.spent)
        reference, floor = design.reference(world), world.baseline
        ordinary_law = 'dynamics' if law in ('aliased', 'misdirected') else law
        if candidate == 'incumbent':
            ordinary_law = 'stationary'
        policy = DeadlineController(reference if candidate == 'reference' else design.witness(world, ordinary_law))
        catalogue = capability.catalogue
        neutral_mass = catalogue.mixtures[catalogue.names.index(catalogue.ordinary)][0]
        reader = CheckedTrials(EvidenceEpisodes(world, world.read_before_action))
        score = lambda _: world.raw
        horizon = world.interface.horizon + 1
        charges = dict(screen=0, broad=0, pressure=0, gain=0)
        screened, gain = [], 0.
        gain_clock = []

        def collect(mode, scoped, stage):
            start = world.spent
            with patch.object(world, 'discovery_scope', scoped):
                trial, raw, charge, valid = authenticated_reset(world, reader, policy, mode, floor, score)
            charges[stage] += charge
            if stage == 'gain' or stage == 'screen' and arm == SHARED:
                gain_clock.append((start, world.spent, raw))
            if trial.returned < floor or world.blocked:
                raise ValueError('protected audit must preserve the paid retreat floor')
            return raw, None if valid and raw >= floor else 'raw_loss' if valid else 'mode_mismatch'

        def screen():
            for _ in range(binding.SCREEN):
                raw, failure = collect(catalogue.ordinary, True, 'screen')
                if failure:
                    return failure
                screened.append(raw)
            if mean(screened) < floor + binding.SCREEN_GAIN * (1. - floor):
                return 'screen_declined'
            return None

        status = screen() if arm == SEPARATE else None
        if status is None:
            details = dict(start=world.spent, fit_charge=0, source=())
            deadline = world.spent + (len(catalogue.names) - 1) * challenge.REPAIR_CHALLENGES * horizon
            status = challenge.repair_challenge(world, reference, capability, deadline, seed, floor, score, details)
            charges['broad'] = details['fit_charge']

        with patch.object(entry.admission, 'RESET_REPEATS', PRESSURE_REPEATS):
            modes = entry.schedule(capability, seed)
        if status is None:
            for mode in modes[:-entry.GAIN_RESERVE]:
                _, status = collect(mode, False, 'pressure')
                if status:
                    break
        if status is None and arm == SHARED:
            status = screen()

        if status is None:
            returns = list(screened) if arm == SHARED else []
            scoped = arm == SHARED
            gain = scoped_gain(returns, neutral_mass, floor) if scoped else 0.
            while len(returns) < entry.GAIN_RESERVE and gain <= 0.:
                raw, status = collect(catalogue.ordinary, scoped, 'gain')
                if status:
                    break
                returns.append(raw)
                gain = scoped_gain(returns, neutral_mass, floor) if scoped else entry.gain_lower(returns, floor)
            if status is None:
                status = 'approved' if gain > 0. else 'gain_unresolved'

        if sum(charges.values()) != world.spent or world.discovery_scope or any(world.discovery_strata):
            raise ValueError('each authenticated audit phase must charge its own reset exactly once')
        if switch:
            base.update(switch=switch, approved_after_edit=status == 'approved' and world.spent > switch,
                        gain_evidence_pre_edit=sum(end <= switch for _, end, _ in gain_clock),
                        gain_evidence_post_edit=sum(start >= switch for start, _, _ in gain_clock),
                        gain_evidence_crossing_edit=sum(start < switch < end for start, end, _ in gain_clock),
                        last_gain_payout=gain_clock[-1][2] if gain_clock else None,
                        last_gain_above_screen=bool(gain_clock and gain_clock[-1][2] >= floor + binding.SCREEN_GAIN * (1. - floor)))
        return dict(base, status=status, approved=status == 'approved', charge=world.spent, neutral_mass=neutral_mass,
                    gain_lower=gain, **{f'{phase}_charge': amount for phase, amount in charges.items()})
    finally:
        world.close()


def compare(identity):
    return [evaluate(identity, arm) for arm in ARMS]


def compare_edit(case):
    band, draw = case
    switch = Random(f'{EDIT_NAMESPACE}:{band}:{draw}').randint(*EDIT_WINDOWS[band])
    identity = ENGRAVE, 'objective', draw, 'incumbent'
    return [dict(evaluate(identity, arm, switch=switch), edit_window=band) for arm in ARMS]


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--workers', type=int, default=4)
    cli.add_argument('--within-audit-edits', action='store_true')
    args = cli.parse_args()
    if args.within_audit_edits:
        execute, cases = compare_edit, product(range(len(EDIT_WINDOWS)), range(64))
    else:
        execute = compare
        cases = [(ENGRAVE, law, draw, 'witness') for law, draw in product(design.regimes(ENGRAVE), DRAWS)]
        cases.extend((ENGRAVE, 'stationary', draw, 'reference') for draw in DRAWS)
        cases.extend((REFUSAL, law, DRAWS[0], 'witness') for law in design.regimes(REFUSAL))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for group in pool.map(execute, cases) for row in group])
