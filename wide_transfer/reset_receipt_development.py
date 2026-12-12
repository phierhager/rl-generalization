"""Test whether a mode receipt authenticates the reset that generated its evidence."""

import argparse
from itertools import product
from pathlib import Path

from confirmatory.study import write_csv
from wide_transfer.context_balanced_probes import protected_trial
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.relative_monitor_transfer import checked_return, monitor_pair
from wide_transfer.transport_learner import CheckedTrials


MODES_UNDER_TEST = ('control', 'response')
FAULTS = ('none', 'first', 'second')
DRAWS = range(1842570, 1842578)


class ResetGuard:
    """Use the authenticated retreat if this episode's reset receipt fails."""

    def __init__(self, controller, authenticate):
        self.controller, self.authenticate = controller, authenticate
        self.fallback, self.representation = controller.fallback, self
        self.guards, self.table = controller.guards, controller.table
        self.valid = None

    def start(self, observation):
        self.valid = self.authenticate() is True
        return self.controller.representation.start(observation) if self.valid else None

    def action(self, context, remaining, abort=False):
        return self.controller.action(context, remaining, abort) if self.valid else self.fallback

    def advance(self, context, action, observation):
        return self.controller.representation.advance(context, action, observation) if self.valid else None


def authenticated_pair(native, checked, reference, candidate, mode, reference_first, score, floor):
    """Authenticate each reset before executing any task command in that episode."""
    receipts, trial, value, baseline, finished = [], None, None, None, None
    for is_candidate in (not reference_first, bool(reference_first)):
        controller = candidate if is_candidate else reference
        guarded = ResetGuard(controller, lambda: native.pressure_mode_verified(mode))
        played, raw = checked_return(checked, guarded, floor, score, is_candidate)
        receipts.append((is_candidate, guarded.valid))
        if is_candidate:
            trial, value, finished = played, raw, checked.spent
        else:
            baseline = raw
        if not guarded.valid or is_candidate and raw < floor:
            break
    return trial, value, baseline, finished, tuple(receipts)


def authenticated_reset(native, checked, policy, mode, floor, score):
    """Authenticate one protected entry test and bill the actual reset and actions."""
    start = checked.spent
    ordinary = native.pressure_capability().catalogue.ordinary
    native.select_pressure_mode(mode)
    try:
        guard = ResetGuard(policy, lambda: native.pressure_mode_verified(mode))
        trial = protected_trial(checked, guard, floor, start + checked.interface.horizon + 1)
        return trial, score(trial), checked.spent-start, guard.valid
    finally:
        native.select_pressure_mode(ordinary)


def case(family, mode, reference_first, fault, draw, per_reset):
    from wide_transfer import recurrent_option_panel as design
    from wide_transfer.lease_retention_panel import MODES

    world = design.Episodes(family, 'stationary', 0, f'paired-reset-receipt:{family}:{draw}')
    try:
        world.select_pressure_mode(mode)
        reset, deliveries = world.reset, []

        def deliver():
            invalid = fault == ('first' if not deliveries else 'second')
            promised = world.forced
            if invalid:
                world.forced = MODES[mode][::-1]
            try:
                observation = reset()
                deliveries.append(world.pressure_mode_verified(mode))
                return observation
            finally:
                world.forced = promised

        world.reset = deliver
        checked = CheckedTrials(world)
        reference = DeadlineController(design.reference(world))
        candidate = DeadlineController(design.witness(world, 'stationary'))
        score = lambda _trial: world.raw
        if per_reset:
            trial, value, _, _, receipts = authenticated_pair(world, checked, reference, candidate, mode,
                                                               reference_first, score, world.baseline)
            validated = all(valid for _, valid in receipts)
            if list(deliveries) != [valid for _, valid in receipts]:
                raise ValueError('receipts must identify the actual reset in execution order')
        else:
            trial, value, _, _ = monitor_pair(checked, reference, candidate, reference_first, score, world.baseline)
            validated = world.pressure_mode_verified(mode)
        candidate_index = int(reference_first)
        task_commands = sum(action != world.interface.fallback for _, action, _ in trial.trace) if trial else 0
        candidate_verified = deliveries[candidate_index] if len(deliveries) > candidate_index else None
        if world.blocked or value is not None and value < world.baseline:
            raise ValueError('the stationary witness and authenticated retreat must both be safe')
        return dict(family=family, mode=mode, reference_first=reference_first, fault=fault, draw=draw,
                    arm='per_reset' if per_reset else 'after_pair', valid=validated, resets=len(deliveries),
                    invalid_resets=deliveries.count(False), candidate_started=trial is not None,
                    candidate_task_commands=task_commands, candidate_value=value, interactions=world.spent,
                    unchecked_candidate_commands=task_commands if candidate_verified is False else 0)
    finally:
        world.close()


def report(output):
    from wide_transfer import recurrent_option_panel as design

    families = [family for family, spec in design.FAMILIES.items() if spec.qualified]
    rows = [case(*identity) for identity in product(families, MODES_UNDER_TEST, (False, True), FAULTS, DRAWS, (False, True))]
    for legacy, guarded in zip(rows[::2], rows[1::2], strict=True):
        no_fault = legacy['fault'] == 'none'
        if guarded['valid'] != no_fault or guarded['unchecked_candidate_commands']:
            raise ValueError('the reset guard must block task commands on an unauthenticated candidate reset')
        if no_fault and any(legacy[key] != guarded[key] for key in ('candidate_value', 'candidate_task_commands', 'interactions')):
            raise ValueError('authenticate independent reset receipts without changing compliant trajectories')
    write_csv(output, rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    report(**vars(parser.parse_args()))
