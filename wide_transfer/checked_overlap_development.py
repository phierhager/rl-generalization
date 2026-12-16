"""Learn delayed reply roles and executable overlap with protected interventions."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import astuple
from itertools import product
from pathlib import Path
from random import Random
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import aggregate_fragment_credit as fragments
from wide_transfer import cyclic_motion as periods
from wide_transfer import cyclic_motion_service as cycle
from wide_transfer import event_segmented_feedback as events
from wide_transfer import evidence_selected_control as discovery
from wide_transfer import readout_decision_selection as admission
from wide_transfer import shared_program_external as design


TAG = 'compiled_delayed_reply_overlap'
SOURCE, RESPONSE, TRAIN, CHECK = 24, 36, 64, 20
OPTIONS = (fragments.REFERENCE, *((0, choice) for choice in range(1, 9)))


def latches(episodes, commands):
    deliveries = defaultdict(Counter)
    residence = defaultdict(list)
    for episode in episodes:
        for words, actions in episode:
            for age, action in enumerate(actions[1:], 1):
                before, after = words[age:age + 2]
                if before != after:
                    deliveries[action][after] += 1
                    if age + 3 < len(words):
                        residence[action, after].append(all(word == after for word in words[age + 1:age + 4]))
    possible = set()
    for action in commands:
        count = deliveries[action].total()
        if count < 12:
            continue
        for word, times in deliveries[action].items():
            stays = residence[action, word]
            if (len(stays) >= 12 and sum(stays) / len(stays) >= .85 and times / count >= .85
                    and all(deliveries[other][word] == 0 for other in commands if other != action)):
                possible.add((action, word))
    return possible


def layout(logs, commands):
    if len(logs) != SOURCE:
        return None
    cues = tuple(sorted({words[0] for words, _ in logs}))
    if not 2 <= len(cues) <= fragments.MAX_CUES:
        return None
    episodes = tuple(events.segments(logs, cues))
    counts = {len(episode) for episode in episodes}
    if len(counts) != 1 or next(iter(counts)) < 3:
        return None
    halves = episodes[::2], episodes[1::2]
    for half in halves:
        appearances = Counter(words[0] for episode in half for words, _ in episode)
        if min(appearances[cue] for cue in cues) < 2:
            return None
    matches = latches(halves[0], commands) & latches(halves[1], commands)
    if len(matches) != 1:
        return None
    latch, settled = matches.pop()
    widest = max(len(words) for episode in episodes for words, _ in episode)
    return periods.Calendar(cues, widest + 1, settled, latch), counts.pop()


class Pulses:
    guards, table = {}, {}

    def __init__(self, reference, commands, plan, seed):
        self.fallback, self.representation = reference.fallback, self
        self.reference, self.commands, self.plan = reference, commands, plan
        self.random = Random(seed)

    def start(self, reading):
        return 0, self.random.randint(1, 4), self.reference.representation.start(reading[0])

    def advance(self, context, command, reading):
        age, offset, baseline = context
        if reading[0] in self.plan.cues:
            age, offset = 0, self.random.randint(1, 4)
        else:
            age += 1
        return age, offset, self.reference.representation.advance(baseline, command, reading[0])

    def action(self, context, remaining, abort=False):
        if abort:
            return self.fallback
        age, offset, baseline = context
        if age >= offset and age % 4 == offset % 4 and age < self.plan.period - 3:
            return self.random.choice(self.commands)
        return self.reference.action(baseline, remaining)


def response_rows(logs, plan):
    return [(word, actions[age - 1], actions[age - 2], actions[age - 3])
            for episode in events.segments(logs, plan.cues) for words, actions in episode
            for age, word in enumerate(words) if age >= 3 and word != plan.settled]


def response_map(hits, drives, vocabulary):
    pooled = tuple(Counter(row[lag] for row in hits) for lag in (1, 2, 3))
    found = defaultdict(list)
    for word in vocabulary:
        conditioned = [row for row in hits if row[0] == word]
        if len(conditioned) < 5:
            return None
        scores = []
        for command in drives:
            advantage = max(sum(row[lag] == command for row in conditioned) / len(conditioned)
                            - pooled[lag - 1][command] / len(hits) for lag in (1, 2, 3))
            scores.append((advantage, command))
        strongest, weaker = sorted(scores, reverse=True)
        if strongest[0] < .12 or strongest[0] - weaker[0] < .08:
            return None
        found[strongest[1]].append(word)
    return tuple(tuple(found[drive]) for drive in drives) if all(len(found[drive]) == 2 for drive in drives) else None


def infer_responses(logs, plan, drives, *, required=RESPONSE):
    if len(logs) != required:
        return None
    halves = (response_rows(logs[::2], plan), response_rows(logs[1::2], plan))
    tables = [Counter(row[0] for row in half) for half in halves]
    if any(len(table) != 5 for table in tables) or tables[0].keys() != tables[1].keys():
        return None
    idle = tables[0].most_common(1)[0][0]
    if tables[1].most_common(1)[0][0] != idle:
        return None
    public = tuple(sorted(tables[0].keys() - {idle}))
    options = [response_map(half, drives, public) for half in halves]
    return options[0] if options[0] == options[1] else None


class Controller:
    guards, table = {}, {}

    def __init__(self, reference, specification, evidence, seed=None):
        layout_record, self.drives, self.responses, binding = specification
        self.plan = periods.Calendar(*layout_record)
        self.offers = dict(enumerate((*self.drives, self.plan.latch)))
        self.reference, self.fallback, self.representation = reference, reference.fallback, self
        self.evidence, self.binding, self.random = evidence, dict(binding), Random(seed) if seed is not None else None
        self.assignments = []

    def read(self, observation):
        return observation[0] if self.evidence else observation

    def goal(self, word):
        option = self.binding.get(word, fragments.REFERENCE)
        if self.random is not None and word in self.plan.cues:
            option = self.random.choice(OPTIONS)
            self.assignments.append((word, option))
        return option[1]

    def start(self, observation):
        word = self.read(observation)
        self.assignments.clear()
        return 0, word, self.goal(word), (-20, -20), None, self.reference.representation.start(word)

    def advance(self, context, command, observation):
        age, _, goal, stamps, recent, baseline = context
        word = self.read(observation)
        baseline = self.reference.representation.advance(baseline, command, word)
        if word in self.plan.cues:
            return 0, word, self.goal(word), (-20, -20), None, baseline
        age += 1
        if goal:
            for role, labels in enumerate(self.responses):
                if word in labels:
                    positive = word == labels[(goal - 1) >> (1 + role) & 1]
                    stamps = (age if positive else -20, stamps[1]) if role == 0 else (stamps[0], age if positive else -20)
                    recent = role if positive else recent
        return age, word, goal, stamps, recent, baseline

    def action(self, context, remaining, abort=False):
        age, word, goal, stamps, recent, baseline = context
        if abort:
            return self.fallback
        if not goal or age <= 0 or age >= self.plan.period or word == self.plan.settled:
            return self.reference.action(baseline, remaining)
        target = (goal - 1) & 1
        if recent == target and all(age - stamp <= 3 for stamp in stamps):
            return self.plan.latch
        other = 1 - target
        return self.drives[other if age - stamps[other] > 2 else target]


def restore(reference, _horizon, rules, *, evidence=False):
    return discovery.base.DeadlineController(Controller(reference, rules[0][0][2], evidence))


def learn_goals(trials, reference, plan, count, drives, responses, seed):
    specification = astuple(plan), drives, responses, ()
    controller = Controller(reference, specification, True, f'{seed}:objective-assignments')
    actor = discovery.base.DeadlineController(controller)
    keys, outcomes = [], []
    for _ in range(TRAIN + CHECK):
        result = trials.sample(actor, 'overlap_terminal_credit')
        if result is None or len(controller.assignments) != count:
            return (), None
        keys.append(tuple(controller.assignments))
        outcomes.append((result[1] - trials.floor) / (1. - trials.floor))
    fitted, error = fragments.fit(keys, outcomes, plan, OPTIONS, contextual=True, training=TRAIN)
    _, binding = fitted[0][0][2]
    return (((TAG, 'cue', (*specification[:3], binding)), ()),), error


def learn(family, law, seed, *, isolated):
    world = design.Episodes(family, law, 0, f'{seed}:fit')
    try:
        cap, reference = world.pressure_capability(), design.reference(world)
        commands = tuple(action for action in cap.allowed_commands if action != reference.fallback)
        trials = discovery.Trials(world, cap, 18_000, world.baseline, lambda _: world.raw)
        with patch.object(world, 'discovery_scope', True):
            plan_proof = layout(cycle.sample(trials, reference, commands, seed, SOURCE, 'overlap_frame'), commands)
            if not plan_proof:
                return False, None, (), None, world.spent
            plan, count = plan_proof
            active = tuple(command for command in commands if command != plan.latch)
            drives = tuple(command for command in active if command != cap.substitute)
            if len(drives) != 2:
                return True, None, (), None, world.spent
            if isolated:
                probes = Pulses(reference, active, plan, f'{seed}:overlap_pulses')
                logs = cycle.interventions.histories(trials, probes, RESPONSE, 'overlap_isolated')
            else:
                logs = cycle.sample(trials, reference, active, seed, RESPONSE, 'overlap_mixed')
            responses = infer_responses(logs, plan, drives)
            if not responses:
                return True, None, (), None, world.spent
            rules, error = learn_goals(trials, reference, plan, count, drives, responses, seed)
        return True, responses, rules, error, world.spent
    finally:
        world.close()


def case(identity):
    family, law, draw = identity
    seed = f'disclosed-overlap-intervention:{family}:{draw}'
    records = []
    for isolated in (False, True):
        frame, replies, rules, error, spent = learn(family, law, seed, isolated=isolated)
        with patch.object(admission, 'restore', restore), patch.object(admission.pressure, 'RESET_REPEATS', 16):
            result = admission.admit_and_assess(design, family, law, seed, rules, spent)
        records.append(dict(family=family, law=law, draw=draw, isolated=isolated, frame=frame, replies=replies,
                            proposed=bool(rules), credit_error=error, cost=spent, offered=result['offered'],
                            raw_losses=result['losses'], status=result['audit']['status']))
    return records


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--smoke', action='store_true')
    outcome = parser.add_mutually_exclusive_group()
    outcome.add_argument('--adverse', action='store_true')
    outcome.add_argument('--no-latch', action='store_true')
    args = parser.parse_args()
    family = design.tasks.OVERLAP
    if args.no_latch:
        from wide_transfer import evidence_selected_external_panel as design

        family = design.tasks.RACES
        laws = 'stationary', 'observation'
        draws = (2098660,) if args.smoke else range(2098660, 2098676)
    elif args.adverse:
        laws = 'aliased', 'misdirected'
        draws = (2098602,) if args.smoke else range(2098640, 2098656)
    else:
        laws = 'stationary', 'dynamics', 'observation', 'objective', 'actions'
        draws = (2098601,) if args.smoke else range(2098620, 2098636)
    roster = product((family,), laws, draws)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for batch in pool.map(case, roster, chunksize=2) for row in batch])
