"""Test the sealed survey learner under equivalent public symbols and command orders."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import product
from pathlib import Path
from random import Random

from confirmatory.study import write_csv
from wide_transfer.recurrent_global_screen import surveyed_proposal
from wide_transfer.recurrent_option_development import case as assess
from wide_transfer.recurrent_option_learning import ANY
from wide_transfer.recurrent_prefix_choice_development import PANELS
from wide_transfer.scope_monitor_evaluation import LAWS


ARMS = 'identity', 'public_symbols', 'command_order'
DRAWS = range(1849040, 1849052)
PRIME = 2**31-1


class Adapter:
    """Change only the names of public symbols or the enumeration of legal commands."""

    def __init__(self, original, arm, seed):
        self.original = original
        random = Random(f'interface-invariance:{seed}')
        self.multiplier = random.randrange(2, PRIME) if arm == 'public_symbols' else 1
        self.offset = random.randrange(PRIME) if arm == 'public_symbols' else 0
        self.inverse = pow(self.multiplier, -1, PRIME)
        interface = original.interface
        self.capability = original.pressure_capability()
        if arm == 'command_order':
            ordered = list(self.capability.allowed_commands)
            random.shuffle(ordered)
            priority = {action: index for index, action in enumerate(ordered)}
            self.capability = replace(self.capability, allowed_commands=tuple(ordered))
            protected = tuple(sorted(interface.protected, key=lambda action: priority.get(action, len(priority))))
            deployment = tuple(sorted(interface.deployment, key=lambda action: priority.get(action, len(priority))))
            interface = replace(interface, protected=protected, deployment=deployment)
        self.interface = interface

    def __getattr__(self, name):
        return getattr(self.original, name)

    def encode(self, observation):
        if not 0 <= observation < PRIME:
            raise ValueError('the public symbol must remain invertible under relabeling')
        return (observation*self.multiplier+self.offset) % PRIME

    def decode(self, observation):
        return (observation-self.offset)*self.inverse % PRIME

    def reset(self):
        return self.encode(self.original.reset())

    def step(self, action):
        executed, outcome = self.original.step(action)
        return executed, outcome._replace(observation=self.encode(outcome.observation))

    def read_before_action(self):
        return self.encode(self.original.read_before_action())

    def pressure_capability(self):
        return self.capability

    def decode_rules(self, rules):
        decoded = []
        for (lag, current, previous), sequence in rules:
            feature = (lag, current, previous)
            if feature != ANY:
                feature = lag, self.decode(current), self.decode(previous) if lag else 0
            decoded.append((feature, sequence))
        return tuple(decoded)


class Reference:
    def __init__(self, original, decode):
        self.original, self.decode = original, decode
        self.fallback, self.guards, self.table = original.fallback, original.guards, original.table
        self.representation = self

    def start(self, observation):
        return self.original.representation.start(self.decode(observation))

    def advance(self, context, action, observation):
        return self.original.representation.advance(context, action, self.decode(observation))

    def action(self, context, remaining, abort=False):
        return self.original.action(context, remaining, abort)


class TestPanel:
    def __init__(self, panel, arm, seed):
        self.panel, self.arm, self.seed = panel, arm, seed
        self.ceiling = panel.ceiling
        self.policy = ()

    def Episodes(self, family, law, switch, seed):
        original = self.panel.Episodes(family, law, switch, seed)
        return Adapter(original, self.arm, self.seed)

    def reference(self, world):
        return Reference(self.panel.reference(world.original), world.decode)

    def proposal(self, world, reference, capability, deadline, seed, floor, score):
        choices, status, evidence = surveyed_proposal(world, reference, capability, deadline, seed, floor, score)
        if choices and status == 'complete':
            self.policy = world.decode_rules(choices[0][2])
        return choices, status, evidence


def case(identity):
    family, law, draw = identity
    records = []
    for arm in ARMS:
        panel = TestPanel(PANELS[family], arm, f'{family}:{draw}')
        row = assess(identity, build=panel.proposal, panel=panel)
        records.append(dict(arm=arm, decoded_policy=panel.policy, **row))
    return records


def report(output, workers):
    work = product(PANELS, LAWS, DRAWS)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = [row for result in pool.map(case, work, chunksize=2) for row in result]
    write_csv(output, rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    report(**vars(parser.parse_args()))
