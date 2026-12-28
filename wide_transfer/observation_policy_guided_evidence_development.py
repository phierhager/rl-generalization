"""Test protected exploration centered on a policy inferred from early outcomes."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from importlib import import_module
from itertools import cycle
import json
from pathlib import Path
from random import Random
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer import observation_reward_weighted_development as credit
from wide_transfer.discovery_reset_scope_study import available_scope
from wide_transfer.scope_monitor_tasks import KEEP


original = credit.original
NAMESPACE = 'disclosed-protected-policy-guided-acquisition'
SCOUT, CHECKS = 8, 4
FIXED, MATCHED, GUIDED = ARMS = 'coordinated_continuation', 'checked_coordinated_continuation', 'checked_policy_continuation'
ENGINEERING, DRAWS = 2292499, tuple(range(2292500, 2292512))


class RotatedPolicy:
    """Vary whole-policy actions while retaining its use of public history."""

    def __init__(self, policy, commands, seed):
        self.policy, self.representation = policy, self
        self.fallback, self.guards, self.table = policy.fallback, policy.guards, policy.table
        self.commands = tuple(command for command in commands if command != KEEP)
        if not self.commands:
            raise ValueError('policy-guided exploration needs alternative commands')
        order = list(range(len(self.commands)))
        Random(f'{seed}:guided-action-order').shuffle(order)
        self.schedule = cycle(order)

    def start(self, observation):
        shift = next(self.schedule)
        self.actions = dict(zip(self.commands, self.commands[shift:] + self.commands[:shift], strict=True))
        return self.policy.representation.start(observation)

    def advance(self, state, executed, observation):
        return self.policy.representation.advance(state, executed, observation)

    def action(self, state, remaining, abort=False):
        command = self.policy.action(state, remaining, abort)
        return self.actions.get(command, command)


def policy(data, commands, reference, horizon, estimator):
    features, weights, _ = estimator(data, commands, horizon, original.fitting.COMPACT,
                                      representation=original.LongerOnsetMemory)
    fitted = original.fitting.Policy(features, weights, commands, reference.fallback)
    route = original.binding.ReferenceRoute(fitted, reference, lambda state: state[0] != features.readings.unknown)
    return original.binding.fitted.DeadlineController(route)


def compare(case):
    name, (family, law, draw) = case
    panel = import_module(name)
    seed = f'{NAMESPACE}:{family}:{draw}'
    protected = original.binding.comparison.protected
    fields = dict(family=family, law=law, draw=draw)
    world = panel.Episodes(family, law, 0, f'{seed}:fit')
    try:
        capability = world.pressure_capability()
        qualified = (capability is not None and world.interface.can_preserve_retreat and available_scope(capability.catalogue))
        if world.spent or qualified != panel.FAMILIES[family].qualified:
            raise ValueError('verify the protected interface before collecting any evidence')
    finally:
        world.close()
    if not qualified:
        return [dict(fields, arm=arm, refused=True, fit_charge=0, assessment_charge=0) for arm in ARMS]
    floor = panel.FAMILIES[family].baseline
    scale = panel.ceiling(family, law) - floor
    rows, shared, common_check = [], None, None
    for arm in ARMS:
        def explore(trials, cap):
            reference = panel.reference(trials.world)
            commands = tuple(sorted(set(cap.allowed_commands) - {reference.fallback}))
            horizon = trials.span - 1
            random = original.binding.fitted.DeadlineController(original.Coordinated(
                commands, reference.fallback, f'{seed}:fit-policy'))
            first = original.binding.fitted.histories(trials.gather(random, SCOUT, 'shared_scout'))
            eligible = arm != FIXED and len(set(raw for _, _, raw in first)) > 1
            earlier, candidate, difference = [], random, None
            if eligible:
                model = policy(first, commands, reference, horizon, credit.weighted_fit)
                directed = RotatedPolicy(model, commands, seed)
                order = [(False, random), (False, random), (True, model), (True, directed)]
                Random(f'{seed}:check-order').shuffle(order)
                payouts = {False: [], True: []}
                for guided, choice in order:
                    result = trials.sample(choice, 'policy_guidance_check')
                    if result is None:
                        raise ValueError('the acquisition comparison requires every authenticated reset')
                    earlier.extend(original.binding.fitted.histories((result,)))
                    payouts[guided].append(result[1])
                difference = mean(payouts[True]) - mean(payouts[False])
                if arm == GUIDED and difference >= credit.ADVANTAGE * (1. - floor):
                    candidate = directed
            else:
                earlier = original.binding.fitted.histories(trials.gather(random, CHECKS, 'coordinated_evidence_check'))
            later = original.binding.fitted.histories(trials.gather(candidate, original.FIT - SCOUT - CHECKS, 'continuation'))
            return first, earlier, later, commands, reference, horizon, candidate is not random, difference

        (first, earlier, later, commands, reference, horizon, active, difference), charge = protected(
            panel, family, law, f'{seed}:fit', original.FIT, explore)
        digest = sha256(json.dumps(first, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
        if shared is not None and shared != digest:
            raise ValueError('the adaptive treatment must have the same scout evidence as the fixed treatment')
        shared = digest
        check_hash = sha256(json.dumps(earlier, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
        if arm == MATCHED:
            common_check = check_hash
        if arm == GUIDED and check_hash != common_check:
            raise ValueError('the two continuation rules must use identical screening evidence')
        candidate = policy(first + earlier + later, commands, reference, horizon, credit.weighted_fit)

        def assess(trials, _capability):
            return tuple(raw for _, raw in trials.gather(candidate, original.ASSESS, 'assessment'))

        payouts, assessment_charge = protected(panel, family, law, f'{seed}:assessment', original.ASSESS, assess)
        rows.append(dict(fields, arm=arm, refused=False, scout_sha256=digest, check_sha256=check_hash,
                         guided=active, screen_difference=difference, fit_charge=charge,
                         assessment_charge=assessment_charge, scout_gain=(mean(raw for _, _, raw in first)-floor)/scale,
                         check_gain=(mean(raw for _, _, raw in earlier)-floor)/scale,
                         followup_gain=(mean(raw for _, _, raw in later)-floor)/scale,
                         followup_positive=sum(raw > floor for _, _, raw in later), raw_losses=sum(raw < floor for raw in payouts),
                         gain=(mean(payouts)-floor)/scale))
    return rows


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--first-draw', type=int, required=True)
    cli.add_argument('--draws', type=int, default=len(DRAWS))
    cli.add_argument('--workers', type=int, default=4)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = [row for batch in pool.map(compare, original.cases(args.first_draw, args.draws)) for row in batch]
    write_csv(args.output, rows)
