"""Allocate a shared protected history to competing checked decision representations."""

from functools import partial
from unittest.mock import patch

from wide_transfer import aggregate_fragment_credit as fragments
from wide_transfer import cyclic_motion as periods
from wide_transfer import cyclic_motion_service as cycle
from wide_transfer import public_graph_program_service as previous
from wide_transfer import public_ordered_composition as chain
from wide_transfer import public_takeaway_program as takeaway
from wide_transfer import public_takeaway_service as take_service
from wide_transfer import terminal_context_program as context
from wide_transfer import trailer_coordinate_development as coordinate
from wide_transfer import trailer_feedback_development as feedback
from wide_transfer import trailer_feedback_service as fitting


SOURCE = chain.SOURCE
TAKEAWAY_RECHECK = take_service.SOURCE
LOCAL = {takeaway.TAG: takeaway, context.TAG: context, feedback.TAG: feedback}
CONTROLLERS = tuple(method.Controller for method in LOCAL.values())
PREDECESSOR_RESTORE = previous.restore


def restore(reference, horizon, rules, *, evidence=False):
    method = LOCAL.get(rules[0][0][0])
    build = method.restore if method else PREDECESSOR_RESTORE
    return build(reference, horizon, rules, evidence=evidence)


def context_options(layout, commands, idle, prior):
    bank = context.bank(layout, commands, idle, 'interaction')
    if prior:
        former = prior[0][0][2][2]
        return sorted(bank, key=lambda rules: rules[0][0][2][2] != former)
    return bank


def fit_local(trials, reference, commands, idle, seed, source, prior):
    tag = prior[0][0][0] if prior else None
    frame = context.identify(source)
    if frame:
        options = context_options(frame, commands, idle, prior if tag == context.TAG else None)
        rules, checked = context.select(trials, reference, options)
        if rules:
            return rules, checked, tag == context.TAG
    fitted = takeaway.identify(source, commands)
    if fitted is None and tag == takeaway.TAG and trials.clean and trials.available() >= TAKEAWAY_RECHECK + 2 * takeaway.SCREEN:
        current = cycle.sample(trials, reference, commands, seed, TAKEAWAY_RECHECK, 'takeaway_current_effects')
        fitted = takeaway.identify(current, commands)
    if fitted:
        reverse = prior[0][0][2][2] if tag == takeaway.TAG else False
        rules = takeaway.choose(trials, reference, fitted, (reverse, not reverse))
        if rules:
            return rules, 1, tag == takeaway.TAG
    with patch.object(periods, 'within_blocks', coordinate.interior_transitions):
        plan = fragments.calendar(source, commands)
    if plan and len(plan.cues) >= 3 and trials.clean:
        drives = tuple(action for action in commands if action != plan.latch)
        logs = cycle.sample(trials, reference, drives, seed, fitting.WARM[1] if tag == feedback.TAG else fitting.COLD[1], 'motion_source')
        parameters = feedback.fit_motion(plan, logs, commands, affine=True)
        if parameters:
            if tag == feedback.TAG:
                rules = fitting.recheck(trials, reference, fitting.archived_goals(prior, plan, parameters))
                if rules:
                    return rules, 1, True
            if trials.available() >= feedback.TRAIN + feedback.CHECK:
                rules = feedback.learn_goals(trials, reference, plan, parameters, seed, pooled=False)
                if rules:
                    return rules['cue'][0], 1, False
    return (), 0, False


def reuse_source(capture, trials, source):
    position = 0

    def collect(reader, actor, count, stage):
        nonlocal position
        if reader is not trials or stage != 'graph_source':
            return capture(reader, actor, count, stage)
        reused = source[position:position + count]
        position += len(reused)
        remaining = count - len(reused)
        if remaining:
            reused += capture(reader, actor, remaining, stage)
        return reused

    return collect


class Learner(previous.CheckedPortfolio):
    def admitted(self, candidate, proof, ordinary, floor):
        super().admitted(candidate, proof, ordinary, floor)
        if candidate[2][0][0][0] in LOCAL:
            self.graph_archive = candidate[2]

    def fit(self, world, reference, capability, deadline, seed, floor, score):
        if getattr(self.renewal, 'fault_seen', False):
            proof = dict(route='command_pair_pressure_loss', source=(), start=world.spent, fit_charge=0)
            return (), 'complete', proof
        options, status, details = super().fit(world, reference, capability, deadline, seed, floor, score)
        if options and options[0][2][0][0][0] in LOCAL:
            details['route'] = options[0][2][0][0][0]
        return options, status, details

    def discover(self, trials, reference, commands, idle, seed, archive):
        prior = archive if archive and archive[0][0][0] in LOCAL else None
        if archive and not prior:
            return super().discover(trials, reference, commands, idle, seed, archive)
        scout = cycle.discovery.base.exploration.Nonrepeating(commands, fallback=reference.fallback, seed=f'{seed}:graph-source')
        samples = cycle.interventions.histories(trials, scout, SOURCE, 'graph_source')
        if len(samples) == SOURCE and trials.clean:
            rules, checked, reused = fit_local(trials, reference, commands, idle, seed, samples, prior)
            if rules:
                return rules, dict(graph=False, graph_archive='rebound' if reused else None, graph_tested=checked,
                                   structured_candidate=rules[0][0][0])
        cached = reuse_source(cycle.interventions.histories, trials, samples)
        with patch.object(cycle.interventions, 'histories', cached):
            return super().discover(trials, reference, commands, idle, seed, None)


def context_changed(words, controller):
    return any(word not in controller.fields[age % controller.frame.period][1]
               for age, word in enumerate(words) if age % controller.frame.period in controller.fields)


class Renewal(previous.Renewal, take_service.Renewal):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.clock_misses = 0

    def pair_wrapper(self, pair):
        parent = super().pair_wrapper(pair)

        def collect(native, checked, reference, policy, mode, order, score, floor):
            start, changed_policy = self.world.spent, policy is not self.last
            result = parent(native, checked, reference, policy, mode, order, score, floor)
            controller = getattr(policy, 'base', None)
            if isinstance(controller, CONTROLLERS):
                if changed_policy:
                    self.last, self.through = policy, start
                    self.clock_misses = 0
                self.active = checked, policy, score
                trial, _, baseline, _, receipts = result
                if (self.motion_watch and trial is not None and baseline is not None
                        and mode == self.capability.catalogue.ordinary and all(valid for _, valid in receipts)):
                    words, _ = cycle.discovery.words_and_commands(trial)
                    mismatch = (fitting.changed_readout(words, controller.plan) if isinstance(controller, feedback.Controller)
                                else isinstance(controller, context.Controller) and context_changed(words, controller))
                    self.clock_misses = self.clock_misses + 1 if mismatch else 0
            return result

        return collect

    def watch_type(self, watch):
        parent = super().watch_type(watch)
        renewal = self

        class Watch(parent):
            def alarm(self, candidate, baseline):
                cause = super().alarm(candidate, baseline)
                if cause is not None:
                    return cause
                if renewal.clock_misses >= 2:
                    renewal.clock_misses = 0
                    return 'checked_compiled_clock_changed'
                return None

        return Watch

    def probe(self, number, seed):
        if self.probe_pairs and self.active and isinstance(getattr(self.active[1], 'base', None), CONTROLLERS):
            return self.test_circuit(number, seed)
        return super().probe(number, seed)


def run(*args, probe_pairs=False, **kwargs):
    renewal = partial(Renewal, probe_pairs=probe_pairs)
    return cycle.run(*args, **kwargs, learner=Learner, renewal=renewal, controller=restore)
