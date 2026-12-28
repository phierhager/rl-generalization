"""Fit continuations from checked public start events on disclosed task variants."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import event_boundary_development as event


replay, trial = event.earlier.replay, event.trajectory
protected = event.earlier.protected
TAG = 'event_started_preview_replay'


def signature(prefix, waiting):
    return prefix[0], tuple(sorted(word for word in prefix[1:-1] if word != waiting)), prefix[-1]


class EventPreview(event.EventPulse):
    def __init__(self, reference, trigger, waiting, *, bank=None, commands=(), seed=None, measured=True):
        super().__init__(reference, trigger, None)
        self.bank, self.waiting, self.evidence = bank, waiting, measured
        self.commands = commands
        self.random.seed(seed)

    def start(self, observation):
        state = super().start(observation)
        prefix = (self.reading(observation),)
        began = 0 if state[3] else None
        plan = self.bank.get(signature(prefix, self.waiting)) if self.bank is not None and began is not None else None
        return state, prefix, began, plan

    def advance(self, live, action, observation):
        history, prefix, began, plan = live
        tracked = super().advance(history, action, observation)
        age, word = tracked[0][0], self.reading(observation)
        if began is None:
            prefix += (word,)
            if tracked[3]:
                began = age
                plan = self.bank.get(signature(prefix, self.waiting)) if self.bank is not None else None
        if plan is not None:
            progress = age-began
            if progress >= len(plan) or plan[progress][0] != word:
                plan = None
        return tracked, prefix, began, plan

    def action(self, live, remaining, abort=False):
        tracked, _, began, plan = live
        age, base = tracked[0]
        if abort or began is None:
            return self.reference.action(base, remaining, abort)
        if self.bank is None:
            return self.random.choice(self.commands)
        return plan[age-began][1] if plan else self.reference.action(base, remaining)


def first(trigger, words):
    return next((age for key, age in event.events(words) if key == trigger), None)


def fit_bank(samples, trigger, waiting, floor):
    bank = {}
    for trace, payoff in samples:
        words, commands = trial.path(trace)
        start = first(trigger, words)
        if payoff <= floor or start is None or start >= len(commands):
            continue
        key = signature(words[:start+1], waiting)
        if key not in bank or payoff > bank[key][0]:
            policy = tuple(zip(words[start:len(commands)], commands[start:], strict=True))
            bank[key] = payoff, policy
    return {key: policy for key, (_, policy) in bank.items()}


def restore(reference, _horizon, rules, *, evidence=False):
    (tag, _, (trigger, waiting, bank)), _ = rules[0]
    if tag != TAG:
        raise ValueError('expected a checked event continuation')
    return trial.DeadlineController(EventPreview(reference, trigger, waiting, bank=bank, measured=evidence))


def compare(identity):
    jittered, family, law, draw = identity
    current = event.panel(jittered)
    seed = f'disclosed-event-continuation:{family}:{draw}'
    world = current.Episodes(family, law, 0, f'{seed}:train')
    try:
        cap, reference = world.pressure_capability(), current.reference(world)
        trials = trial.evidence.Trials(world, cap, protected.FIT_BUDGET, world.baseline, lambda _: world.raw)
        reference_records = []
        collect = trials.gather

        def record(actor, count, stage):
            observations = collect(actor, count, stage)
            if stage == 'preview_reference':
                reference_records.extend(trajectory for trajectory, _ in observations)
            return observations

        samples, waiting = [], None
        with (patch.object(trials, 'gather', record), patch.object(world, 'discovery_scope', True)):
            trigger = event.event_search(trials, reference, cap, seed, balanced=True)
            search_charge = world.spent
            if trigger and trials.clean:
                plateau = Counter()
                for logged in reference_records:
                    words, _ = trial.path(logged)
                    stop = first(trigger, words)
                    if stop is not None:
                        plateau.update(words[1:stop])
                if plateau:
                    waiting = plateau.most_common(1)[0][0]
                commands = tuple(command for command in cap.allowed_commands if command != reference.fallback)
                source = EventPreview(reference, trigger, None, commands=commands, seed=f'{seed}:compositions')
                samples = collect(trial.DeadlineController(source), trials.available(), 'event_continuation_fit')
        fit_charge, floor = world.spent, world.baseline
        if sum(receipt[2] for receipt in trials.receipts) != fit_charge:
            raise ValueError('charge the full boundary discovery and continuation fit')
    finally:
        world.close()
    rows = []
    for arm, omitted in (('literal_idle_mass', None), ('omit_waiting', waiting)):
        bank = fit_bank(samples, trigger, omitted, floor) if trigger and trials.clean else {}
        rules = (((TAG, arm, (trigger, omitted, bank)), ()),) if bank else ()
        refusal, expense = None, 0
        if rules:
            with patch.object(protected, 'design', current):
                refusal, expense, _ = protected.sentinel(family, law, seed, fit_charge)
        with patch.object(protected.audit, 'restore', restore):
            scores = protected.audit.admit_and_assess(current, family, law, seed, rules if refusal is None else (),
                                                       fit_charge + expense)
        audit = scores.pop('audit')
        scores.pop('mode')
        rows.append(dict(jittered=jittered, family=family, law=law, draw=draw, arm=arm, trigger=trigger,
                         omitted=omitted, boundary_charge=search_charge, fit_charge=fit_charge,
                         trained=len(samples), contexts=len(bank), admission=audit['status'], **scores))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--first-draw', type=int, required=True)
    parser.add_argument('--draws', type=int, default=8)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    cases = product((False, True), event.JITTERED, ('stationary', 'observation', 'actions'),
                    range(args.first_draw,args.first_draw+args.draws))
    with ProcessPoolExecutor(max_workers=4) as pool:
        write_csv(args.output, [row for batch in pool.map(compare, cases) for row in batch])
