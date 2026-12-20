"""Find and test sparse procurement motion queries using public protected trajectories."""

import argparse
from collections import Counter
from itertools import product
from pathlib import Path
from random import Random

from confirmatory.study import write_json
from wide_transfer import first_disagreement_comparison as scope
from wide_transfer import history_return_live_development as live
from wide_transfer import procurement_terminal_evidence as proc

from wide_transfer.checked_inventory_effects import fragments, identify, pooled, possible_effects, projections, recorded
from wide_transfer.checked_inventory_readout import layouts

FIT, BOOT = 24, 4
CLOCKS = (4, 8, 12, 16, 20, 24)
ARMS = ('repeated', 'balanced_reading', 'balanced_projection')


class MotionScout:
    table, guards = {}, {}

    def __init__(self, layout, ranks, fallback):
        self.layout, self.ranks, self.fallback = layout, ranks, fallback
        self.representation = self

    def start(self, obs):
        return self.layout.decode(obs[0]), -1

    def advance(self, state, _action, obs):
        event = self.layout.decode(obs[0])
        return event, state[1] + bool(event and event.phase == 0)

    def action(self, data, remaining, abort=False):
        if abort:
            return self.fallback
        reading, lot = data
        if reading is None or reading.context not in self.ranks:
            return proc.KEEP
        ranking = self.ranks[reading.context]
        stage, command = ranking[lot % len(ranking)]
        return command if stage == reading.phase else proc.KEEP

    def contradiction(self, _context, _action, _outcome):
        return False


def rankings(layout, trials, commands, projected, seed):
    active = tuple(command for command in commands if command != proc.KEEP)
    edges = recorded(layout, trials, active)
    raw = Counter(key for key, *_ in edges)
    rng = Random(seed)
    available = tuple(product(range(layout.phases-1), range(len(active))))
    profiles = sorted(set(r.context for words, pressed, _ in trials
                          for word in words[:-1] if (r := layout.decode(word)) is not None))
    if projected:
        candidates, smallest = [], float('inf')
        parts = fragments(edges)
        inventory = tuple(product(profiles, range(layout.phases), range(len(active))))
        for group in projections(layout):
            current = pooled(group, parts)
            if not current:
                continue
            size = len({group.key(*role) for role in inventory})
            if size < smallest:
                candidates, smallest = [], size
            if size == smallest:
                coverage = Counter()
                for key, n in raw.items():
                    coverage[group.key(*key)] += n
                candidates.append((group, current, coverage))
    else:
        candidates = []
    all_effects = (1 << len(possible_effects(layout)))-1
    ranks = {}
    for profile in profiles:
        def prefer(choice):
            role = (profile, *choice)
            if candidates:
                distinctions = {fitted.get(group.key(*role), all_effects) for group, fitted, coverage in candidates}
                support = min(coverage[group.key(*role)] for group, fitted, coverage in candidates)
                capacity = max(mask.bit_count() for mask in distinctions)
            else:
                distinctions, support, capacity = (), raw[role], 0
            return (-len(distinctions), support, -capacity, raw[role], rng.random())
        ranks[profile] = [(phase, active[index]) for phase, index in sorted(available, key=prefer)]
    return ranks


def acquire(trials, capability, arm, seed):
    fallback = trials.world.interface.fallback
    commands = tuple(sorted(set(capability.allowed_commands)-{fallback}))
    repeat = live.DeadlineController(proc.explore.Repeated(commands, fallback, f'{seed}:motion'))
    history = live.histories(trials.gather(repeat, BOOT, 'common_exploration'))
    chart = layouts(history[:BOOT//2], history[BOOT//2:], proc.KEEP)
    proposed = chart[0] if len(chart) == 1 else None
    for i in range(BOOT, FIT):
        actor = repeat
        if arm != ARMS[0] and proposed is not None:
            schedule = rankings(proposed, history, commands, arm == ARMS[-1], f'{seed}:{i}')
            actor = live.DeadlineController(MotionScout(proposed, schedule, fallback))
        got = live.histories(trials.gather(actor, 1, arm))
        if len(got) != 1:
            raise ValueError('the protected exploration must produce a complete history')
        history += got
    return history, commands


def demo(replicates):
    result = []
    for law, draw in product(('stationary','dynamics','objective','observation'), range(replicates)):
        seed = f'disclosed-procurement-queries-engineering:{draw}:{law}'
        first = None
        for arm in ARMS:
            def gather(trials, capability):
                return acquire(trials, capability, arm, seed)
            (sample, commands), charge = scope.protected(proc.panel, proc.task.BUNDLES, law, f'{seed}:fit', FIT, gather)
            if first is not None and first != sample[:BOOT]:
                raise ValueError('all arms must share the same protected boot history')
            first = sample[:BOOT]
            row = {}
            for t in CLOCKS:
                charts = layouts(sample[:t//2],sample[t//2:t],proc.KEEP)
                model = None
                if len(charts) == 1:
                    model, _ = identify(charts[0],sample[:t],commands,proc.KEEP)
                row[t] = bool(model)
            result.append(dict(law=law,draw=draw,arm=arm,model=row,charge=charge))
    return result


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--replicates',type=int,default=1)
    cli.add_argument('--output',type=Path,required=True)
    args = cli.parse_args()
    write_json(args.output,demo(args.replicates))
