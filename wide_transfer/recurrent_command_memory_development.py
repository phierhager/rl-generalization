"""Test learned two-phase repeat rules on disjoint disclosed environment resets."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from itertools import combinations, islice, product
from pathlib import Path
from random import Random
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer import lease_retention_panel as design
from wide_transfer.absolute_lease_audit import Observation, certify
from wide_transfer.context_balanced_probes import protected_trial
from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.guarded_transfer import OPERATIONAL
from wide_transfer.recurrent_external_family_development import authenticated
from wide_transfer.recurrent_history_partition_development import diverse_observations
from wide_transfer.recurrent_intervention_development import DEPTH, features
from wide_transfer.scope_monitor_tasks import KEEP, REVERSE, SECURE
from wide_transfer.trajectory_screen_development import follows
from wide_transfer.transport_learner import CheckedTrials


DRAWS = range(1840310, 1840318)
ANY_READING = (-1, 0, 0)
COMMANDS = {'fixed_command': ((SECURE,), (REVERSE,)),
            'two_phase': ((SECURE, REVERSE), (REVERSE, SECURE))}
TARGETS, BLOCKS, RULES, SCREEN, LEASE, ASSESSED = 18, 8, 5, 8, 100, 128


@dataclass(frozen=True)
class Context:
    reading: int
    history: tuple
    counts: tuple


class CyclicFeedback:
    """Run a finite learned command sequence each time a rule recurs."""

    guards, table = {}, {}

    def __init__(self, fallback, rules, visible):
        self.fallback, self.rules, self.visible = fallback, rules, visible
        self.representation = self

    def observation(self, observed):
        return observed[0] if self.visible else observed

    def start(self, observation):
        return Context(self.observation(observation), (), (0,) * len(self.rules))

    def match(self, state):
        available = features(state.reading, state.history)
        return next((i for i, (feature, _) in enumerate(self.rules)
                     if feature == ANY_READING or feature in available), None)

    def action(self, state, _remaining, abort=False):
        if abort:
            return self.fallback
        number = self.match(state)
        if number is None:
            return KEEP
        commands = self.rules[number][1]
        return commands[state.counts[number] % len(commands)]

    def advance(self, state, action, observation):
        match = self.match(state) if action in (SECURE, REVERSE) else None
        counts = tuple(count + (match == index) for index, count in enumerate(state.counts))
        return Context(self.observation(observation), (*state.history, state.reading)[-DEPTH:], counts)


def fitted_rules(family, law, seed):
    world = design.Episodes(family, law, 0, f'command-memory-fit:{seed}')
    try:
        checked = CheckedTrials(world)
        keys = tuple(islice(diverse_observations(checked, world), TARGETS))
        choices, charges = {}, {}
        # Both arms use the same passive log and the same number of complete
        # treatments for each feature. Outcomes from the other arm stay out.
        for arm, sequences in COMMANDS.items():
            data, start = defaultdict(list), checked.spent
            generator = Random(f'command-memory-order:{seed}')
            for block in range(BLOCKS):
                jobs = list(product(keys, sequences))
                generator.shuffle(jobs)
                for key, repeat in jobs:
                    policy = DeadlineController(CyclicFeedback(world.interface.fallback, ((key, repeat),), False))
                    experience = protected_trial(checked, policy, world.baseline, checked.spent + world.interface.horizon + 1)
                    changes = sum(action in (SECURE, REVERSE) for _, action, _ in experience.trace)
                    data[key, repeat, block % 2].append((world.raw, changes))
            proposed = []
            for key, repeat in product(keys, sequences):
                observations = [data[key, repeat, fold] for fold in (0, 1)]
                if any(sum(changed > 0 for _, changed in values) < BLOCKS // 4
                       or any(raw < world.baseline for raw, _ in values) for values in observations):
                    continue
                gain = min(mean(item[0] for item in values) for values in observations) - world.baseline
                if gain > .008:
                    proposed.append((gain, key, repeat))
            chosen = []
            for _, key, repeat in sorted(proposed, reverse=True):
                if all(key[1] != old[1] for old, _ in chosen):
                    chosen.append((key, repeat))
                if len(chosen) == RULES:
                    break
            choices[arm], charges[arm] = tuple(chosen), checked.spent - start
        passive_charge = checked.spent - sum(charges.values())
        return choices, dict((arm, charge + passive_charge) for arm, charge in charges.items())
    finally:
        world.close()


def screen(family, law, seed, rules):
    world = design.Episodes(family, law, 0, f'command-memory-screen:{seed}')
    try:
        checked = CheckedTrials(EvidenceEpisodes(world, world.read_before_action))
        modes = ('response', 'control', 'both', 'ordinary')
        losses, choices = [], []
        for size in range(len(rules), 0, -1):
            for subset in combinations(rules, size):
                policy = DeadlineController(CyclicFeedback(world.interface.fallback, subset, True))
                if any(follows(policy, past) for past in losses):
                    continue
                values = []
                for mode, _ in product(modes, range(SCREEN)):
                    path, payout = authenticated(world, checked, policy, mode)
                    if payout < world.baseline:
                        losses.append(path)
                        break
                    if mode == 'ordinary':
                        values.append(payout)
                else:
                    if mean(values) > world.baseline:
                        choices.append((mean(values), subset))
            if choices:
                break
        return max(choices)[1] if choices else (), checked.spent
    finally:
        world.close()


def final_evidence(family, law, seed, rules):
    world = design.Episodes(family, law, 0, f'command-memory-audit:{seed}')
    try:
        checked = CheckedTrials(EvidenceEpisodes(world, world.read_before_action))
        policy = DeadlineController(CyclicFeedback(world.interface.fallback, rules, True))

        def collect(mode, _phase, _index):
            before = checked.spent
            _, payout = authenticated(world, checked, policy, mode)
            return Observation(payout, checked.spent - before, True)

        proof = (certify(world.pressure_capability().catalogue, collect, baseline=world.baseline,
                         episode_cap=world.interface.horizon + 1, remaining=12_288, lease=LEASE,
                         seed=seed, ordinary_reserve=32) if rules else None)
    finally:
        world.close()
    world = design.Episodes(family, law, 0, f'command-memory-assess:{seed}')
    try:
        checked = CheckedTrials(EvidenceEpisodes(world, world.read_before_action))
        returns, switches = [], []
        for _ in range(ASSESSED):
            trace, payout = authenticated(world, checked, policy, 'ordinary')
            changed = [action for _, action, _ in trace.trace if action in (SECURE, REVERSE)]
            switches.append(sum(a != b for a, b in zip(changed, changed[1:])))
            returns.append(payout)
        share = OPERATIONAL * (mean(returns) - world.baseline) / (design.ceiling(family, law) - world.baseline)
        approved = proof is not None and proof.approved
        return dict(status=proof.status if proof else 'no_fit', approved=approved, candidate_gain=share,
                    certified_gain=share if approved else 0., raw_losses=sum(x < world.baseline for x in returns),
                    mean_switches=mean(switches), audit_charge=proof.interactions if proof else 0)
    finally:
        world.close()


def case(identity):
    family, law, draw = identity
    seed = f'{family}:{law}:{draw}'
    proposals, fit_charge = fitted_rules(family, law, seed)
    rows = []
    for name, rules in proposals.items():
        retained, pressure_charge = screen(family, law, seed, rules)
        rows.append(dict(family=family, law=law, draw=draw, arm=name, rules=len(retained), fitting=fit_charge[name],
                         pressure_charge=pressure_charge, **final_evidence(family, law, seed, retained)))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    families = [name for name, spec in design.FAMILIES.items() if spec.qualified]
    work = product(families, ('stationary', 'dynamics', 'aliased', 'misdirected'), DRAWS)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        records = [row for group in pool.map(case, work) for row in group]
    write_csv(args.output, records)
