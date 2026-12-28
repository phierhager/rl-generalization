"""Compare fixed and evidence-guided queries using report order and inferred landmarks."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from itertools import permutations
from pathlib import Path
from random import Random
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer import checked_event_order as event
from wide_transfer import live_report_group_external as design
from wide_transfer import observed_report_structure_development as original


REPEAT, FIXED, ADAPTIVE = ARMS = 'repeated_public_scout', 'fixed_ordered_query_bank', 'adaptive_ordered_query_bank'
NAMESPACE = 'disclosed-protected-event-order-adaptive-probes'
SCOUT, QUERIES = 8, 16
ENGINEERING, DRAWS = 2295199, tuple(range(2295200, 2295232))
live, protected = original.live, original.protected


class MeasuredBindings:
    """Retain maps consistent with an unknown monotone binary payout threshold."""

    def __init__(self, structure, commands, seed):
        self.structure = structure
        self.bank = list(permutations(commands, len(structure.labels)))
        Random(f'{seed}:ordered-query-bank').shuffle(self.bank)
        self.surviving = {binding: (Fraction(0), Fraction(1)) for binding in self.bank}
        self.indices = {label: position for position, label in enumerate(structure.labels)}
        self.positive = False

    def update(self, history, floor):
        words, commands, raw = history
        pairs = [(self.indices[label], commands[index]) for index, label in self.structure.decisions(words[:len(commands)])]
        if not pairs:
            return
        self.positive |= raw > floor
        valid = {}
        for binding, (lower, upper) in self.surviving.items():
            matched = Fraction(sum(binding[index] == command for index, command in pairs), len(pairs))
            if raw > floor:
                upper = min(upper, matched)
            else:
                lower = max(lower, matched)
            if lower < upper:
                valid[binding] = lower, upper
        self.surviving = valid

    def choose(self, query_number, arm):
        if arm == FIXED:
            return self.bank[query_number % len(self.bank)]
        return next(iter(self.surviving), None)

    def selection(self):
        return next(iter(self.surviving), None) if self.positive else None


def collect(family, law, seed, arm):
    def gather(trials, capability):
        reference = design.reference(trials.world)
        commands = tuple(sorted(set(capability.allowed_commands) - {reference.fallback}))
        repeat = live.live.DeadlineController(live.binding.exploration.Repeated(commands, reference.fallback, f'{seed}:fit-policy'))
        initial = tuple(live.live.histories(trials.gather(repeat, SCOUT, 'shared_event_order_scout')))
        if len(initial) != SCOUT:
            raise ValueError('require the registered shared scout histories')
        structure = event.infer(initial)
        exercise = structure is not None and len(structure.labels) <= len(commands)
        versions = MeasuredBindings(structure, commands, seed) if exercise else None
        updated, queries = [], []
        if versions is not None:
            for history in initial:
                versions.update(history, trials.floor)
        for turn in range(QUERIES):
            binding = versions.choose(turn, arm) if versions is not None and arm != REPEAT else None
            actor = repeat if binding is None else live.live.DeadlineController(event.OrderedPolicy(structure, binding, reference))
            sample = trials.sample(actor, 'protected_event_order_query')
            if sample is None:
                raise ValueError('a scout needs a complete authenticated protected receipt')
            history, = live.live.histories((sample,))
            updated.append(history)
            queries.append(binding)
            if versions is not None:
                versions.update(history, trials.floor)
        return initial, tuple(updated), commands, reference, trials.span - 1, versions, tuple(queries)

    return protected(design, family, law, f'{seed}:fit', SCOUT + QUERIES, gather)


def compare(identity):
    family, law, draw = identity
    seed = f'{NAMESPACE}:{family}:{draw}'
    shared = dict(family=family, law=law, draw=draw)
    if not original.verify_scope(design, family, law, f'{seed}:scope'):
        return [dict(shared, arm=arm, refused=True, fit_charge=0, screen_charge=0, assessment_charge=0) for arm in ARMS]
    floor, width = design.FAMILIES[family].baseline, design.ceiling(family, law) - design.FAMILIES[family].baseline
    rows = []
    for arm in ARMS:
        (initial, later, commands, reference, horizon, versions, queries), charge = collect(family, law, seed, arm)
        candidates, _ = original.propose(initial + later, commands, reference, horizon, floor, seed)
        binding = versions.selection() if versions is not None else None
        if binding is not None:
            candidates = {name: actor for name, actor in candidates.items() if not name.startswith('group_')}
            candidates['group_ordered'] = live.live.DeadlineController(event.OrderedPolicy(versions.structure, binding, reference))
        selected, accepted, _, screen_charge, screen_losses = original.screen(
            design, family, law, seed, original.GROUPED, candidates, floor)
        actor = candidates[selected] if accepted else live.live.DeadlineController(reference)

        def assess(trials, _capability):
            return tuple(raw for _, raw in trials.gather(actor, original.ASSESS, 'independent_ordered_query_assessment'))

        paid, assessment_charge = protected(design, family, law, f'{seed}:assessment', original.ASSESS, assess)
        raw_losses = sum(raw < floor for _, _, raw in initial + later) + screen_losses + sum(raw < floor for raw in paid)
        positive = sum(raw > floor for _, _, raw in later)
        rows.append(dict(shared, arm=arm, refused=False, initial_sha256=original.encoding(initial),
                         followup_sha256=original.encoding(later), queries_sha256=original.encoding(queries),
                         assessment_sha256=original.encoding(paid), fit_charge=charge, screen_charge=screen_charge,
                         assessment_charge=assessment_charge, raw_losses=raw_losses, followup_positive=positive,
                         total_positive=positive + sum(raw > floor for _, _, raw in initial),
                         bank_sha256=original.encoding(versions.bank if versions else ()),
                         ordered=versions is not None, ordered_queries=sum(binding is not None for binding in queries),
                         surviving=len(versions.surviving) if versions else None, ordered_nomination=binding is not None,
                         identified=bool(versions and len(versions.surviving)==1 and versions.positive),
                         selected=selected, accepted=accepted, gain=(mean(paid)-floor)/width))
    return rows


def roster(draw, draws=1):
    for family in design.FAMILIES:
        for law in design.regimes(family):
            for identity in range(draw, draw + draws):
                yield family, law, identity


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--draw', type=int, default=ENGINEERING)
    cli.add_argument('--workers', type=int, default=6)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for batch in pool.map(compare, roster(args.draw)) for row in batch])
