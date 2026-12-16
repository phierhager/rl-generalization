"""Plan a delayed commitment from histories of anonymous replies."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import astuple
from itertools import product
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import aggregate_fragment_credit as fragments
from wide_transfer import checked_overlap_development as overlap
from wide_transfer import cyclic_motion_service as cycle
from wide_transfer import event_segmented_feedback as events
from wide_transfer import evidence_selected_control as discovery
from wide_transfer import readout_decision_selection as admission
from wide_transfer import shared_program_external as disclosure


OPTIONS = (fragments.REFERENCE, *((0, choice) for choice in range(1, 5)))
TAG = 'compiled_anonymous_reply_overlap'
MISSING, LIMIT = -1, 4
INITIAL = ((MISSING, LIMIT, LIMIT, MISSING),)


class AnonymousService(disclosure.tasks.DualService):
    def observe(self, regime, active):
        word = super().observe('stationary', False)
        if self.REPORT <= word < self.REPORT + 4:
            word = self.REPORT + (word - self.REPORT) % 2
        return self.coded(word, regime, active)


class Layout:
    reference = staticmethod(disclosure.reference)
    ceiling = staticmethod(disclosure.ceiling)

    @staticmethod
    def Episodes(family, law, switch, seed):
        with patch.object(disclosure, 'TASKS', {**disclosure.TASKS, family: AnonymousService}):
            return disclosure.Episodes(family, law, switch, seed)


def learn_symbols(logs, plan, drives):
    settings = []
    for fold in (0, 1):
        seen = Counter()
        tied = defaultdict(set)
        for episode in events.segments(logs[fold::2], plan.cues):
            for words, actions in episode:
                seen.update(words[1:])
                for tick, word in enumerate(words[1:], 1):
                    candidates = [(lag, actions[tick - lag]) for lag in range(1, min(3, tick) + 1)
                                  if actions[tick - lag] in drives]
                    if len(candidates) == 1:
                        tied[word].add(candidates[0])
        for cue in (*plan.cues, plan.settled):
            seen.pop(cue, None)
        if len(seen) != 3:
            return None
        idle = seen.most_common(1)[0][0]
        report = tuple(sorted(seen.keys() - {idle}))
        if any(seen[word] < 8 or {action for _, action in tied[word]} != set(drives) for word in report):
            return None
        lags = {lag for word in report for lag, _ in tied[word]}
        if max(lags) > 2:
            return None
        settings.append((report, tuple(sorted(lags))))
    return settings[0] if settings[0] == settings[1] else None


def next_states(states, command, report, positive, lags):
    updated = set()
    for pending, age0, age1, last in states:
        possibilities = (0, *lags) if command != MISSING else (0,)
        for delay in possibilities:
            arriving = {pending}
            if delay == 1:
                arriving.discard(MISSING)
                arriving.add(command)
            for owner in arriving:
                if report != (owner != MISSING):
                    continue
                ages = [min(LIMIT, age0 + 1), min(LIMIT, age1 + 1)]
                if report:
                    ages[owner] = 0 if positive else LIMIT
                updated.add((command if delay == 2 else MISSING, *ages, owner if positive else last))
    return tuple(sorted(updated))


class Controller(overlap.Controller):
    def __init__(self, reference, specification, evidence, seed=None):
        base, self.lags, self.isolated = specification
        super().__init__(reference, base, evidence, seed=seed)

    def goal(self, word):
        option = self.binding.get(word, fragments.REFERENCE)
        if self.random is not None and word in self.plan.cues:
            option = self.random.choice(OPTIONS)
            self.assignments.append((word, option))
        return option[1]

    def start(self, observation):
        age, word, goal, _, _recent, baseline = super().start(observation)
        return age, word, goal, INITIAL, baseline

    def advance(self, context, command, observation):
        age, _, goal, states, baseline = context
        word = self.read(observation)
        baseline = self.reference.representation.advance(baseline, command, word)
        if word in self.plan.cues:
            return 0, word, self.goal(word), INITIAL, baseline
        role = self.drives.index(command) if command in self.drives else MISSING
        reported = word in self.responses
        positive = bool(goal and word == self.responses[(goal - 1) >> 1])
        states = next_states(states, role, reported, positive, self.lags)
        return age + 1, word, goal, states, baseline

    def action(self, context, remaining, abort=False):
        age, word, goal, states, baseline = context
        if abort:
            return self.fallback
        idle = self.reference.action(baseline, remaining)
        if not goal or not states or age <= 0 or age >= self.plan.period or word == self.plan.settled:
            return idle
        target = (goal - 1) & 1
        if all(last == target and max(age0, age1) <= 3 for _, age0, age1, last in states):
            return self.plan.latch
        if self.isolated and any(pending != MISSING for pending, *_ in states):
            return idle
        other = 1 - target
        stale = any(ages[other] > 2 for _, *ages, _ in states)
        return self.drives[other if stale else target]


def restore(reference, _horizon, rules, *, evidence=False):
    return discovery.base.DeadlineController(Controller(reference, rules[0][0][2], evidence))


def fit_goals(trials, reference, plan, count, drives, replies, lags, isolated, seed):
    base = astuple(plan), drives, replies, ()
    controller = Controller(reference, (base, lags, isolated), True, seed=f'{seed}:anonymous-credit')
    policy = discovery.base.DeadlineController(controller)
    assignments, rewards = [], []
    for _ in range(overlap.TRAIN + overlap.CHECK):
        outcome = trials.sample(policy, 'anonymous_goal_credit')
        if outcome is None or len(controller.assignments) != count:
            return (), None
        assignments.append(tuple(controller.assignments))
        rewards.append((outcome[1] - trials.floor) / (1. - trials.floor))
    compiled, error = fragments.fit(assignments, rewards, plan, OPTIONS, contextual=True, training=overlap.TRAIN)
    _, binding = compiled[0][0][2]
    return (((TAG, 'cue', ((*base[:3], binding), lags, isolated)), ()),), error


def learn(family, law, seed, isolated):
    world = Layout.Episodes(family, law, 0, f'{seed}:fit')
    try:
        cap, reference = world.pressure_capability(), Layout.reference(world)
        commands = tuple(action for action in cap.allowed_commands if action != reference.fallback)
        trials = discovery.Trials(world, cap, 18_000, world.baseline, lambda _: world.raw)
        with patch.object(world, 'discovery_scope', True):
            detected = overlap.layout(cycle.sample(trials, reference, commands, seed, overlap.SOURCE, 'anonymous_layout'), commands)
            if detected is None:
                return False, None, (), None, world.spent
            plan, count = detected
            available = tuple(a for a in commands if a != plan.latch)
            drives = tuple(a for a in available if a != cap.substitute)
            if len(drives) != 2:
                return True, None, (), None, world.spent
            pulses = overlap.Pulses(reference, available, plan, f'{seed}:anonymous-pulses')
            source = cycle.interventions.histories(trials, pulses, overlap.RESPONSE, 'anonymous_reply_survey')
            identified = learn_symbols(source, plan, drives) if len(source) == overlap.RESPONSE else None
            if identified is None:
                return True, None, (), None, world.spent
            replies, lags = identified
            rules, error = fit_goals(trials, reference, plan, count, drives, replies, lags, isolated, seed)
        return True, identified, rules, error, world.spent
    finally:
        world.close()


def case(identity):
    law, draw = identity
    family = disclosure.tasks.OVERLAP
    seed = f'disclosed-anonymous-reply:{family}:{draw}'
    output = []
    for isolated in (False, True):
        frame, replies, rules, error, spent = learn(family, law, seed, isolated)
        with patch.object(admission, 'restore', restore), patch.object(admission.pressure, 'RESET_REPEATS', 16):
            result = admission.admit_and_assess(Layout, family, law, seed, rules, spent)
        output.append(dict(law=law, draw=draw, isolated=isolated, frame=frame, replies=replies,
                           approved=result['approved'], gain=result['offered'], raw_losses=result['losses'], cost=spent,
                           credit_error=error, status=result['audit']['status']))
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    laws = ('stationary', 'dynamics', 'observation', 'objective', 'actions')
    draws = (2098850,) if args.smoke else range(2098860, 2098876)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for group in pool.map(case, product(laws, draws), chunksize=2) for row in group])
