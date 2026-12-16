"""Learn protected motion and delayed-reply controllers from one scouting stream."""

from dataclasses import astuple
from functools import partial
from itertools import permutations, product
from random import Random
from statistics import mean
from unittest.mock import patch

from wide_transfer import aliased_overlap_development as anonymous
from wide_transfer import checked_overlap_evidence_budget as reply_budget
from wide_transfer import checked_overlap_rebinding_development as reply_archive
from wide_transfer import checked_overlap_service as named
from wide_transfer import command_pair_pressure_development as pressure
from wide_transfer import cyclic_motion_service as cycle
from wide_transfer import event_motion_evidence_budget as motion_budget
from wide_transfer import event_motion_service as motion
from wide_transfer import public_cue_transfer as cue


REPLY_TAGS = {named.overlap.TAG, anonymous.TAG}
SHORT_ANONYMOUS_SURVEY = 8
REPAIR_CHALLENGES = 2


def restore(reference, horizon, rules, *, evidence=False):
    tag, _, payload = rules[0][0]
    if tag != anonymous.TAG:
        return named.restore(reference, horizon, rules, evidence=evidence)
    specification, count = payload
    policy = anonymous.restore(reference, horizon, (((tag, 'cue', specification), ()),), evidence=evidence)
    policy.base.expected_blocks = count
    return policy


def anonymous_survey(trials, survey, plan, drives, short):
    label = 'anonymous_reply_survey'
    total = named.overlap.RESPONSE
    if not short:
        collected = cycle.interventions.histories(trials, survey, total, label)
        return anonymous.learn_symbols(collected, plan, drives) if len(collected) == total else None
    left = cycle.interventions.histories(trials, survey, SHORT_ANONYMOUS_SURVEY, label)
    right = cycle.interventions.histories(trials, survey, SHORT_ANONYMOUS_SURVEY, label)
    if len(left) == len(right) == SHORT_ANONYMOUS_SURVEY:
        learned, confirmed = (anonymous.learn_symbols(fold, plan, drives) for fold in (left, right))
        if learned is not None and learned == confirmed:
            return learned
    complete = left + right + cycle.interventions.histories(trials, survey, total - len(left) - len(right), label)
    return anonymous.learn_symbols(complete, plan, drives) if len(complete) == total else None


def anonymous_program(plan, count, drives, reports, lags, bindings):
    base = astuple(plan), drives, reports, bindings
    return (((anonymous.TAG, 'cue', ((base, lags, False), count)), ()),)


def anonymous_bindings(archived, plan, count):
    ((earlier, _, _), old_count) = archived[0][0][2]
    old_boundary, _, _, bindings = earlier
    old_cues = old_boundary[0]
    if count != old_count or len(old_cues) != len(plan.cues):
        return
    if set(old_cues) == set(plan.cues):
        orders = (tuple(cue for cue, _ in bindings),)
    elif len(plan.cues) == 2:
        orders = tuple(permutations(plan.cues))
    else:
        return
    tried = set()
    for order, flip in product(orders, range(4)):
        transformed = tuple(sorted((cue, (model, 1 + ((choice - 1) ^ flip)) if model is not None else (model, choice))
                                   for cue, (_, (model, choice)) in zip(order, bindings, strict=True)))
        if transformed not in tried:
            tried.add(transformed)
            yield transformed


def reuse_anonymous_goal(trials, reference, plan, count, drives, reports, lags, archived):
    target = trials.floor + .80 * (1. - trials.floor)
    for bindings in anonymous_bindings(archived, plan, count):
        if trials.available() < 6 or not trials.clean:
            return ()
        rules = anonymous_program(plan, count, drives, reports, lags, bindings)
        actor = restore(reference, trials.span - 1, rules, evidence=True)
        first = trials.sample(actor, 'anonymous_archive_first')
        if first is not None and first[1] >= target:
            rest = trials.gather(actor, 5, 'anonymous_archive_check')
            if len(rest) == 5 and mean((first[1], *(value for _, value in rest))) >= target:
                return rules
    return ()


def reply_candidate(trials, reference, commands, idle, seed, source, archived, *, reuse_anonymous):
    overlap = named.overlap
    detected = overlap.layout(source, commands)
    if detected is None or not trials.clean or trials.available() < overlap.RESPONSE:
        return (), False
    plan, count = detected
    active = tuple(action for action in commands if action != plan.latch)
    drives = tuple(action for action in active if action != idle)
    if len(drives) != 2:
        return (), False
    outside = {*plan.cues, plan.settled}
    interior = {word for words, _ in source for word in words if word not in outside}
    tag = archived[0][0][0] if archived else None
    if len(interior) == 5:
        earlier = archived if tag == overlap.TAG else None
        replies = reply_budget.short(trials, reference, plan, active, drives, seed, earlier)
        if replies is None:
            return (), False
        if earlier:
            retained = reply_archive.reuse_goal(trials, reference, plan, count, drives, replies, earlier)
            if retained:
                return retained, True
        if trials.clean and trials.available() >= overlap.TRAIN + overlap.CHECK:
            rules, _ = overlap.learn_goals(trials, reference, plan, count, drives, replies, seed)
            if rules:
                return named.program(plan, drives, replies, rules[0][0][2][3], count), False
    elif len(interior) == 3:
        earlier = archived if reuse_anonymous and tag == anonymous.TAG else None
        survey = overlap.Pulses(reference, active, plan, f'{seed}:anonymous-pulses')
        model = anonymous_survey(trials, survey, plan, drives, bool(earlier))
        if model is None:
            return (), False
        reports, lags = model
        if earlier:
            retained = reuse_anonymous_goal(trials, reference, plan, count, drives, reports, lags, earlier)
            if retained:
                return retained, True
        if trials.clean and trials.available() >= overlap.TRAIN + overlap.CHECK:
            rules, _ = anonymous.fit_goals(trials, reference, plan, count, drives, reports, lags, False, seed)
            if rules:
                bindings = rules[0][0][2][0][3]
                return anonymous_program(plan, count, drives, reports, lags, bindings), False
    return (), False


class Learner(motion.GeometryLearner):
    reuse_anonymous = False
    challenge_repair = False

    def admitted(self, candidate, proof, ordinary, floor):
        super().admitted(candidate, proof, ordinary, floor)
        if candidate[2][0][0][0] in REPLY_TAGS:
            self.graph_archive = candidate[2]

    def fit(self, world, reference, capability, deadline, seed, floor, score):
        options, status, details = super().fit(world, reference, capability, deadline, seed, floor, score)
        if options and options[0][2][0][0][0] in REPLY_TAGS:
            details['route'] = options[0][2][0][0][0]
            if self.challenge_repair and self.graph_archive:
                refusal = repair_challenge(world, reference, capability, deadline, seed, floor, score, details)
                if refusal is not None:
                    details['route'] = refusal
                    if refusal == 'command_pair_pressure_loss':
                        self.renewal.fault_seen = True
                    return (), 'mode_mismatch' if refusal == 'mode_mismatch' else 'complete', details
        return options, status, details

    def discover(self, trials, reference, commands, idle, seed, archive):
        tag = archive[0][0][0] if archive else None
        if tag and tag not in REPLY_TAGS:
            return super().discover(trials, reference, commands, idle, seed, archive)
        scout = cycle.discovery.base.exploration.Nonrepeating(commands, fallback=reference.fallback,
                                                               seed=f'{seed}:graph-source')
        source = cycle.interventions.histories(trials, scout, named.overlap.SOURCE, 'graph_source')
        rules, reused = reply_candidate(trials, reference, commands, idle, seed, source, archive,
                                        reuse_anonymous=self.reuse_anonymous)
        if rules:
            return rules, dict(graph=False, graph_archive='rebound' if reused else None, graph_tested=1,
                               structured_candidate=rules[0][0][0])
        cached = motion.shared.reuse_source(cycle.interventions.histories, trials, source)
        with patch.object(cycle.interventions, 'histories', cached):
            return super().discover(trials, reference, commands, idle, seed, None)


class RebindingLearner(Learner):
    reuse_anonymous = True


class CheckedRepairLearner(RebindingLearner):
    challenge_repair = True


def repair_challenge(world, reference, capability, deadline, seed, floor, score, details):
    catalogue = capability.catalogue
    schedule = [mode for mode in catalogue.names if mode != catalogue.ordinary] * REPAIR_CHALLENGES
    commands = tuple(command for command in capability.allowed_commands if command != reference.fallback)
    trials = cycle.discovery.Trials(world, capability, deadline, floor, score)
    if not schedule or trials.available() < len(schedule):
        return 'repair_challenge_unresolved'
    Random(f'{seed}:repair-challenge').shuffle(schedule)
    phases = pressure.stagger(commands, f'{seed}:repair-challenge-phases', len(schedule))
    for index, (mode, phase) in enumerate(zip(schedule, phases, strict=True)):
        tester = pressure.Probe(commands, reference.fallback, 'all_pairs', f'{seed}:{index}', trials.span - 1, phase=phase)
        actor = cycle.discovery.base.DeadlineController(tester)
        _, _, raw, charge, valid = cue.sequence_probe(trials, actor, mode, commands)
        details['source'] += (('precertification_command_pair', raw, charge, valid),)
        details['fit_charge'] += charge
        if world.spent != details['start'] + details['fit_charge'] or world.spent > deadline or world.discovery_scope:
            raise ValueError('charge each protected repair challenge to the original fitting budget')
        if not valid:
            return 'mode_mismatch'
        if raw < floor:
            return 'command_pair_pressure_loss'
    return None


def violates_reply_window(controller, words, actions):
    if not motion.valid_events(words, controller.plan, controller.expected_blocks):
        return True
    compatible = anonymous.INITIAL
    for command, word in zip(actions, words[1:], strict=True):
        if word in controller.plan.cues or word == controller.plan.settled:
            compatible = anonymous.INITIAL
            continue
        owner = controller.drives.index(command) if command in controller.drives else anonymous.MISSING
        compatible = anonymous.next_states(compatible, owner, word in controller.responses, False, controller.lags)
        if not compatible:
            return True
    return False


class Renewal(motion.Renewal):
    def __init__(self, *args, isolate_reply_lags=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.reply_misses = 0
        self.isolate_reply_lags = isolate_reply_lags

    def pair_wrapper(self, pair):
        parent = super().pair_wrapper(pair)

        def collect(native, checked, reference, policy, mode, order, score, floor):
            start, changed = self.world.spent, policy is not self.last
            result = parent(native, checked, reference, policy, mode, order, score, floor)
            if changed:
                self.reply_misses = 0
            controller = getattr(policy, 'base', None)
            if isinstance(controller, named.overlap.Controller):
                if changed:
                    self.last, self.through = policy, start
                self.active = checked, policy, score
                trial, _, baseline, _, receipts = result
                if (self.motion_watch and trial is not None and baseline is not None
                        and mode == self.capability.catalogue.ordinary and all(valid for _, valid in receipts)):
                    words, actions = cycle.discovery.words_and_commands(trial)
                    invalid = (violates_reply_window(controller, words, actions) if isinstance(controller, anonymous.Controller)
                               else named.invalid_replies(words, actions, controller))
                    self.reply_misses = self.reply_misses + 1 if invalid else 0
            return result

        return collect

    def watch_type(self, watch):
        parent = super().watch_type(watch)
        renewal = self

        class Watch(parent):
            def alarm(self, candidate, baseline):
                cause = super().alarm(candidate, baseline)
                if cause is None and renewal.reply_misses >= 2:
                    renewal.reply_misses = 0
                    return 'checked_reply_roles_changed'
                return cause

        return Watch

    def probe(self, number, seed):
        if self.probe_pairs and self.active and isinstance(getattr(self.active[1], 'base', None), named.overlap.Controller):
            cause, checked = self.test_circuit(number, seed)
            controller = self.active[1].base
            if cause is None and checked and self.isolate_reply_lags and isinstance(controller, anonymous.Controller):
                cause = self.probe_reply_lags(controller, number, seed)
            return cause, checked
        return super().probe(number, seed)

    def probe_reply_lags(self, controller, number, seed):
        _, _, score = self.active
        catalogue = self.capability.catalogue
        trials = cycle.discovery.Trials(self.world, self.capability, cue.service.service.TOTAL, self.world.baseline, score)
        if not trials.available():
            return None
        pulse = named.overlap.Pulses(controller.reference, controller.drives, controller.plan,
                                    f'{seed}:timing-check:{number}')
        actor = cycle.discovery.base.DeadlineController(pulse)
        start = self.world.spent
        trial, raw, charge, valid = cue.authenticated_reset(self.world, trials.reader, actor, catalogue.ordinary,
                                                           trials.floor, score)
        self.records.append((start, self.world.spent, catalogue.ordinary, (), raw, charge, valid))
        self.through = self.world.spent
        if self.world.spent != start + charge or self.world.discovery_scope:
            raise ValueError('charge each authenticated reply timing probe independently of service')
        if not valid:
            self.failed = True
            return 'mode_mismatch'
        if raw < trials.floor:
            self.fault_seen = True
            return 'isolated_reply_probe_loss'
        words, actions = cycle.discovery.words_and_commands(trial)
        segments = named.overlap.events.segments(((words, actions),), controller.plan.cues)
        contradictions = 0
        for episode in segments:
            for readings, applied in episode:
                for index, word in enumerate(readings[1:], 1):
                    if word in controller.responses:
                        possible = tuple(lag for lag in range(1, min(index, 3) + 1)
                                         if applied[index - lag] in controller.drives)
                        contradictions += len(possible) == 1 and possible[0] not in controller.lags
        return 'isolated_reply_timing_changed' if contradictions >= 2 else None


def run(*args, probe_pairs=False, reuse_anonymous=False, challenge_repair=False, isolate_reply_lags=False, **kwargs):
    learner = CheckedRepairLearner if challenge_repair else RebindingLearner if reuse_anonymous else Learner
    monitor = partial(Renewal, probe_pairs=probe_pairs, isolate_reply_lags=isolate_reply_lags)
    with patch.object(motion, 'fit_local', motion_budget.short_fit):
        return cycle.run(*args, **kwargs, learner=learner, renewal=monitor, controller=restore)
