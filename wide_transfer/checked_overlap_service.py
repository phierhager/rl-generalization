"""Detect invalid reply structure and recertify delayed-overlap controllers."""

from dataclasses import astuple
from functools import partial
from statistics import mean
from unittest.mock import patch

from wide_transfer import aggregate_fragment_credit as fragments
from wide_transfer import checked_overlap_development as overlap
from wide_transfer import cyclic_motion_service as cycle
from wide_transfer import event_motion_service as parent


def program(plan, drives, responses, binding, count):
    return (((overlap.TAG, 'cue', (astuple(plan), drives, responses, binding, count)), ()),)


def restore(reference, horizon, rules, *, evidence=False):
    tag, _, specification = rules[0][0]
    if tag != overlap.TAG:
        return parent.restore(reference, horizon, rules, evidence=evidence)
    *model, count = specification
    actor = overlap.restore(reference, horizon, (((tag, 'cue', tuple(model)), ()),), evidence=evidence)
    actor.base.expected_blocks = count
    return actor


def reuse_goal(trials, reference, plan, count, drives, responses, archive):
    boundary, _, earlier_replies, binding, earlier_count = archive[0][0][2]
    if count != earlier_count or set(plan.cues) != set(boundary[0]) or set(responses) != set(earlier_replies):
        return ()
    remap = tuple(responses.index(words) for words in earlier_replies)
    target = trials.floor + .80 * (1. - trials.floor)
    for reverse in (False, True):
        recompiled = []
        for cue, (used, choice) in binding:
            if used is None:
                recompiled.append((cue, fragments.REFERENCE))
                continue
            previous = choice - 1
            orientation = sum(((previous >> (1 + role)) & 1) << (1 + remap[role]) for role in (0, 1))
            current = orientation | (remap[previous & 1] ^ int(reverse))
            recompiled.append((cue, (0, current + 1)))
        if trials.available() < 6 or not trials.clean:
            return ()
        rules = program(plan, drives, responses, tuple(recompiled), count)
        actor = restore(reference, trials.span - 1, rules, evidence=True)
        first = trials.sample(actor, 'overlap_archive_first')
        if first is not None and first[1] >= target:
            more = trials.gather(actor, 5, 'overlap_archive_check')
            if len(more) == 5 and mean((first[1], *(value for _, value in more))) >= target:
                return rules
    return ()


def learn_responses(trials, reference, plan, active, drives, seed, archive):
    logs = cycle.sample(trials, reference, active, seed, overlap.RESPONSE, 'learn_delayed_reply_roles')
    return overlap.infer_responses(logs, plan, drives)


def acquire(trials, reference, commands, idle, seed, source, archive):
    detected = overlap.layout(source, commands)
    if detected is None or not trials.clean or trials.available() < overlap.RESPONSE:
        return (), False
    plan, count = detected
    active = tuple(command for command in commands if command != plan.latch)
    drives = tuple(command for command in active if command != idle)
    if len(drives) != 2:
        return (), False
    replies = learn_responses(trials, reference, plan, active, drives, seed, archive)
    if replies is None:
        return (), False
    if archive:
        retained = reuse_goal(trials, reference, plan, count, drives, replies, archive)
        if retained:
            return retained, True
    if not trials.clean or trials.available() < overlap.TRAIN + overlap.CHECK:
        return (), False
    candidate, _ = overlap.learn_goals(trials, reference, plan, count, drives, replies, seed)
    return (program(plan, drives, replies, candidate[0][0][2][3], count), False) if candidate else ((), False)


class Learner(parent.GeometryLearner):
    def admitted(self, candidate, proof, ordinary, floor):
        super().admitted(candidate, proof, ordinary, floor)
        if candidate[2][0][0][0] == overlap.TAG:
            self.graph_archive = candidate[2]

    def fit(self, world, reference, capability, deadline, seed, floor, score):
        options, status, details = super().fit(world, reference, capability, deadline, seed, floor, score)
        if options and options[0][2][0][0][0] == overlap.TAG:
            details['route'] = overlap.TAG
        return options, status, details

    def discover(self, trials, reference, commands, idle, seed, archive):
        if archive and archive[0][0][0] != overlap.TAG:
            return super().discover(trials, reference, commands, idle, seed, archive)
        scout = cycle.discovery.base.exploration.Nonrepeating(commands, fallback=reference.fallback, seed=f'{seed}:graph-source')
        source = cycle.interventions.histories(trials, scout, overlap.SOURCE, 'graph_source')
        rules, reused = acquire(trials, reference, commands, idle, seed, source, archive)
        if rules:
            return rules, dict(graph=False, graph_archive='rebound' if reused else None, graph_tested=1,
                               structured_candidate=overlap.TAG)
        cached = parent.shared.reuse_source(cycle.interventions.histories, trials, source)
        with patch.object(cycle.interventions, 'histories', cached):
            return super().discover(trials, reference, commands, idle, seed, None)


def invalid_replies(words, actions, controller):
    layout = controller.plan
    if not parent.valid_events(words, layout, controller.expected_blocks):
        return True
    roles = {word: command for command, replies in zip(controller.drives, controller.responses, strict=True) for word in replies}
    drives = set(controller.drives)
    dated = [roles[word] not in selected[:2] for word, *selected in overlap.response_rows(((words, actions),), layout)
             if word in roles and len(set(selected[:2]) & drives) < 2]
    return len(dated) >= 4 and mean(dated) >= .50


class Renewal(parent.Renewal):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.reply_misses = 0

    def pair_wrapper(self, pair):
        existing = super().pair_wrapper(pair)

        def collect(native, checked, reference, policy, mode, order, score, floor):
            start, changed = self.world.spent, policy is not self.last
            result = existing(native, checked, reference, policy, mode, order, score, floor)
            controller = getattr(policy, 'base', None)
            if changed:
                self.reply_misses = 0
            if isinstance(controller, overlap.Controller):
                if changed:
                    self.last, self.through = policy, start
                self.active = checked, policy, score
                trial, _, baseline, _, receipts = result
                if (self.motion_watch and trial is not None and baseline is not None
                        and mode == self.capability.catalogue.ordinary and all(valid for _, valid in receipts)):
                    words, actions = cycle.discovery.words_and_commands(trial)
                    self.reply_misses = self.reply_misses + 1 if invalid_replies(words, actions, controller) else 0
            return result

        return collect

    def watch_type(self, watch):
        existing = super().watch_type(watch)
        renewal = self

        class Watch(existing):
            def alarm(self, candidate, baseline):
                cause = super().alarm(candidate, baseline)
                if cause is not None:
                    return cause
                if renewal.reply_misses >= 2:
                    renewal.reply_misses = 0
                    return 'checked_reply_roles_changed'
                return None

        return Watch

    def probe(self, number, seed):
        if self.probe_pairs and self.active and isinstance(getattr(self.active[1], 'base', None), overlap.Controller):
            return self.test_circuit(number, seed)
        return super().probe(number, seed)


def run(*args, probe_pairs=False, **kwargs):
    return cycle.run(*args, **kwargs, learner=Learner, renewal=partial(Renewal, probe_pairs=probe_pairs),
                     controller=restore)
