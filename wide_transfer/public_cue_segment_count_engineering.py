"""Compare retained cues with independent within-segment action counters."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import permutations, product
import json
from unittest.mock import patch

from wide_transfer import evidence_selected_control as discovery
from wide_transfer import public_cue_transfer as memory
from wide_transfer import public_cue_transfer_external_panel as panel
from wide_transfer import readout_decision_selection as admission


FAMILY = panel.tasks.QUOTA
ORDINARY = 'stationary', 'dynamics', 'objective', 'observation', 'actions'
STAGES = {
    'strict': (ORDINARY, range(2056730, 2056738)),
    'pooled': ((*ORDINARY, 'aliased', 'misdirected'), range(2056740, 2056748)),
}
SOURCE = 24
TAG = 'segment_action_counts'


def observed_roles(paths, pooled=False, *, expected=SOURCE):
    """Find independently repeated boundaries and two within-segment event roles."""
    if len(paths) != expected or len({len(path) for path in paths}) != 1:
        return ()
    cohorts = paths[::2], paths[1::2]
    idle = [Counter(word for path in fold for word in path).most_common(1)[0][0] for fold in cohorts]
    if idle[0] != idle[1]:
        return ()
    markers = defaultdict(list)
    for time, column in enumerate(zip(*paths, strict=True)):
        training, checked = (frozenset(column[offset::2]) for offset in range(2))
        if len(training) == 3 and training == checked and idle[0] not in training:
            markers[tuple(sorted(training))].append(time)
    if pooled:
        slots = [tuple(time for time,column in enumerate(zip(*fold, strict=True))
                       if len(set(column)) >= 2 and idle[0] not in column) for fold in cohorts]
        if slots[0] != slots[1] or not slots[0]:
            return ()
        vocabularies = [tuple(sorted({path[time] for path in fold for time in slots[0]})) for fold in cohorts]
        if vocabularies[0] != vocabularies[1] or len(vocabularies[0]) != 3:
            return ()
        markers = {vocabularies[0]: slots[0]}
    fitted = []
    for choices, boundaries in markers.items():
        if len(boundaries) < 3 or boundaries[0] or len(set(b - a for a, b in zip(boundaries[:-1], boundaries[1:], strict=True))) != 1:
            continue
        windows = list(zip(boundaries, (*boundaries[1:], len(paths[0])), strict=True))
        histograms = [Counter(word for word in history[start + 1:stop] if word != idle[0])
                      for history in paths for start, stop in windows]
        offers = tuple(sorted(histograms[0].items()))
        if len(offers) == 2 and all(counter == histograms[0] for counter in histograms):
            fitted.append((choices, offers, len(windows)))
    return fitted[0] if len(fitted) == 1 else ()


def counter_bank(roles, commands):
    if not roles:
        return []
    markers, offers, _ = roles
    quantities = defaultdict(list)
    for bounds in product(*(range(count + 1) for _, count in offers)):
        quantities[sum(bounds)].append(bounds)
    rows = []
    for alternatives in quantities.values():
        if len(alternatives) != len(markers):
            continue
        for counts, binding in product(permutations(alternatives), permutations(commands, len(offers))):
            specification = (tuple(zip(markers, counts, strict=True)),
                             tuple((word, command) for (word, _), command in zip(offers, binding, strict=True)))
            rows.append((((TAG, 'role_counts', specification), ()),))
    return rows


class CounterPolicy:
    guards, table = {}, {}

    def __init__(self, reference, rules, evidence):
        self.reference, self.fallback = reference, reference.fallback
        self.markers, self.offers = dict(rules[0]), dict(rules[1])
        self.events = tuple(self.offers)
        self.evidence, self.representation = evidence, self

    def reading(self, report):
        return report[0] if self.evidence else report

    def start(self, observation):
        word = self.reading(observation)
        return self.reference.representation.start(word), self.markers.get(word, (0, 0)), word

    def advance(self, state, command, observation):
        baseline, counts, last = state
        word = self.reading(observation)
        if word in self.markers:
            counts = self.markers[word]
        elif self.offers.get(last) == command:
            counts = tuple(max(0, count - (event == last)) for count, event in zip(counts, self.events, strict=True))
        return self.reference.representation.advance(baseline, command, word), counts, word

    def action(self, context, remaining, abort=False):
        if abort:
            return self.fallback
        baseline, counts, word = context
        if word in self.offers and counts[self.events.index(word)]:
            return self.offers[word]
        return self.reference.action(baseline, remaining)


def learn(law, seed):
    world = panel.Episodes(FAMILY, law, 0, f'{seed}:source')
    try:
        capability, reference = world.pressure_capability(), panel.reference(world)
        commands = tuple(sorted(set(capability.allowed_commands) - {reference.fallback}))
        active = tuple(command for command in commands if command != capability.substitute)
        actor = discovery.base.DeadlineController(discovery.base.exploration.Nonrepeating(
            commands, reference.fallback, f'{seed}:source-order'))
        trials = discovery.Trials(world, capability, 22528, world.baseline, lambda _: world.raw)
        with patch.object(world, 'discovery_scope', True):
            data = trials.gather(actor, SOURCE, 'segment_source')
        return tuple(discovery.words_and_commands(trial)[0] for trial, _ in data), active, world.spent
    finally:
        world.close()


def query(seed, law, bank, spent):
    world = panel.Episodes(FAMILY, law, 0, f'{seed}:selection')
    try:
        capability, reference = world.pressure_capability(), panel.reference(world)
        trials = discovery.Trials(world, capability, 22528 - spent, world.baseline, lambda _: world.raw)
        with patch.object(world, 'discovery_scope', True), patch.object(memory, 'restore', restore_for_query):
            selected = memory.select(trials, reference, seed, bank, memory.SEARCH, memory.REFINE)
        positive = sum(payoff > world.baseline for _, payoff, _, _ in trials.receipts)
        total = world.spent + spent
    finally:
        world.close()
    with patch.object(admission, 'restore', restore_for_query), patch.object(admission.pressure, 'RESET_REPEATS', 16):
        result = admission.admit_and_assess(panel, FAMILY, law, seed, selected, total)
    return dict(nominations=len(bank), positive_queries=positive, trials=len(trials.receipts),
                gain=result['offered'], status=result['audit']['status'], charged=result['charged'], losses=result['losses'])


MEMORY_RESTORE = memory.restore


def restore_for_query(reference, horizon, rules, *, evidence=False):
    if rules[0][0][0] != TAG:
        return MEMORY_RESTORE(reference, horizon, rules, evidence=evidence)
    return discovery.base.DeadlineController(CounterPolicy(reference, rules[0][0][2], evidence))


def case(identity):
    stage, law, draw = identity
    seed = f'disclosed-segment-count-composition:{draw}'
    histories, commands, spent = learn(law, seed)
    roles = observed_roles(histories)
    cues = memory.cue.cue_pairs(histories)
    bank = [memory.rules_for(spec) for spec in memory.cue.proposals(cues, commands, True)]
    options = {'retained_cue': bank, 'segment_counts': counter_bank(roles, commands)}
    result = dict(law=law, draw=draw, roles=roles)
    if stage == 'pooled':
        pooled = observed_roles(histories, pooled=True)
        result['pooled'] = pooled
        options['pooled_counts'] = counter_bank(pooled, commands)
    result['arms'] = {name: query(seed, law, proposed, spent) for name, proposed in options.items()}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=STAGES)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    laws, draws = STAGES[args.stage]
    with ProcessPoolExecutor(max_workers=args.workers) as workers:
        for row in workers.map(case, product((args.stage,), laws, draws)):
            print(json.dumps(row, sort_keys=True), flush=True)


if __name__ == '__main__':
    main()
