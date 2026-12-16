"""Check, repair and recertify controllers that depend on a circular coordinate."""

from statistics import mean
from unittest.mock import patch

from wide_transfer import cyclic_motion as motion
from wide_transfer import public_rooted_composition as composition
from wide_transfer import public_rooted_role_transfer as rooted


graph = rooted.graph_service
discovery, interventions = rooted.discovery, rooted.interventions
ROOTED_RESTORE = rooted.restore
REBIND_RESETS, PAYOFF_RESETS = 16, 6


def restore(reference, horizon, rules, *, evidence=False):
    if rules[0][0][0] == motion.TAG:
        return motion.restore(reference, horizon, rules, evidence=evidence)
    return ROOTED_RESTORE(reference, horizon, rules, evidence=evidence)


def sample(trials, reference, commands, seed, count, label):
    scout = discovery.base.exploration.Uniform(commands, fallback=reference.fallback, seed=f'{seed}:{label}')
    return interventions.histories(trials, scout, count, label)


def valid_words(words, calendar, cycle):
    known = {*calendar.cues, calendar.settled, *cycle}
    return all(word in known and (word in calendar.cues) == (age % calendar.period == 0)
               for age, word in enumerate(words))


def rebind(histories, calendar, chart):
    if len(histories) != REBIND_RESETS or any(not valid_words(words, calendar, chart.cycle) for words, _ in histories):
        return None
    folds = [motion.motion_rows(histories[fold::2], calendar) for fold in (0, 1)]
    if any(len(motion.alphabet(rows)) < .85 * len(chart.cycle) for rows in folds):
        return None
    effects = motion.checked_drives(folds, chart.cycle)
    return motion.Chart(chart.cycle, *effects, chart.agreement, chart.locality) if effects else None


def check_goal(trials, reference, calendar, chart, sign, magnitude):
    if trials.available() < 2 * PAYOFF_RESETS:
        return ()
    for orientation in (sign, -sign):
        proposal = motion.rules(calendar, chart, orientation, magnitude, 'lifted')
        actor = restore(reference, trials.span - 1, proposal, evidence=True)
        first = trials.sample(actor, 'archived_excursion_first')
        if first is None:
            return ()
        required = trials.floor + .80 * (1. - trials.floor)
        if first[1] >= required:
            repeats = trials.gather(actor, PAYOFF_RESETS - 1, 'archived_excursion_gain')
            if len(repeats) == PAYOFF_RESETS - 1 and mean((first[1], *(raw for _, raw in repeats))) >= required:
                return proposal
    return ()


class Learner(rooted.Learner):
    def admitted(self, candidate, proof, ordinary, floor):
        super().admitted(candidate, proof, ordinary, floor)
        if candidate[2][0][0][0] == motion.TAG:
            self.graph_archive = candidate[2]

    def fit(self, world, reference, capability, deadline, seed, floor, score):
        options, status, details = graph.Learner.fit(self, world, reference, capability, deadline, seed, floor, score)
        if options:
            header = options[0][2][0][0]
            if header[0] == composition.TAG:
                details.update(route=header[0], tree_mode=header[1])
            elif header[0] == motion.TAG:
                details['route'] = motion.TAG
        return options, status, details

    def discover(self, trials, reference, commands, idle, seed, archive):
        prior = archive if archive and archive[0][0][0] == motion.TAG else None
        if prior:
            archived_plan, archived_chart, old_sign, amplitude, _ = prior[0][0][2]
            old_calendar, old_chart = motion.Calendar(*archived_plan), motion.Chart(*archived_chart)
            continuation = tuple(action for action in commands if action != old_calendar.latch)
            if old_calendar.latch in commands and trials.available() >= REBIND_RESETS + 2 * PAYOFF_RESETS:
                check = sample(trials, reference, continuation, seed, REBIND_RESETS, 'archived_excursion_motion')
                chart = rebind(check, old_calendar, old_chart)
                if chart:
                    proposal = check_goal(trials, reference, old_calendar, chart, old_sign, amplitude)
                    if proposal:
                        return proposal, dict(graph=False, graph_tree=False, graph_archive='rebound', graph_tested=1,
                                              cycle=True, cycle_archive='retained_chart')
            archive = None
        source, histories = [], interventions.histories

        def keep_source(reader, actor, count, stage):
            records = histories(reader, actor, count, stage)
            if stage == 'graph_source':
                source.extend(records)
            return records

        with patch.object(interventions, 'histories', keep_source):
            options, info = super().discover(trials, reference, commands, idle, seed, archive)
        if options or info['graph_frame'] or not trials.clean:
            return options, info
        calendar = motion.calendar(source, commands)
        if calendar is None or trials.available() < motion.CONTINUATION:
            return (), info
        continuation = tuple(command for command in commands if command != calendar.latch)
        logs = sample(trials, reference, continuation, seed, motion.CONTINUATION, 'fresh_excursion_motion')
        chart = motion.fit(logs, calendar)
        info['cycle'] = bool(chart)
        if not chart:
            return (), info
        if prior and calendar.period == old_calendar.period:
            proposal = check_goal(trials, reference, calendar, chart, old_sign, amplitude)
            if proposal:
                info.update(graph_archive='rebound', graph_tested=info['graph_tested'] + 1,
                            cycle_archive='retained_excursion')
                return proposal, info
        bank = motion.screening_bank(calendar, chart, 'lifted')
        return motion.choose(trials, reference, bank, seed), info


def mismatch(controller, words, commands):
    if not valid_words(words, controller.calendar, controller.phase):
        return True
    observed = motion.motion_rows(((words, commands),), controller.calendar)
    movements = []
    for before, action, after in observed:
        if action in controller.steps:
            measured = motion.increment(controller.phase[before], controller.phase[after], len(controller.phase))
            movements.append(abs(measured) > .045 and measured * controller.steps[action] < 0.)
    return len(movements) >= 4 and mean(movements) >= .35


class Renewal(rooted.Renewal):
    def __init__(self, *args, motion_watch, **kwargs):
        super().__init__(*args, **kwargs)
        self.motion_watch, self.motion_misses = motion_watch, 0
        self.motion_words_misses = 0

    def pair_wrapper(self, pair):
        parent = super().pair_wrapper(pair)

        def collect(native, checked, reference, policy, mode, order, score, floor):
            start = self.world.spent
            result = parent(native, checked, reference, policy, mode, order, score, floor)
            controller = getattr(policy, 'base', None)
            if isinstance(controller, motion.Controller):
                if policy is not self.last:
                    self.last, self.through = policy, start
                    self.motion_misses = 0
                    self.motion_words_misses = 0
                self.active = checked, policy, score
                trial, _, baseline, _, receipts = result
                if (self.motion_watch and trial is not None and baseline is not None
                        and mode == self.capability.catalogue.ordinary and all(valid for _, valid in receipts)):
                    words, commands = discovery.words_and_commands(trial)
                    self.motion_misses = self.motion_misses + 1 if mismatch(controller, words, commands) else 0
                    words_changed = not valid_words(words, controller.calendar, controller.phase)
                    self.motion_words_misses = self.motion_words_misses + 1 if words_changed else 0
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
                if renewal.motion_misses >= 2:
                    renewal.motion_misses = 0
                    return 'checked_circular_motion_changed'
                return None

        return Watch


def run(world, reference, seed, floor, score, *, archive, renew, cue_watch=False, require_cues=True, motion_watch=False,
        learner=Learner, renewal=Renewal, controller=restore):
    def build(*args, **kwargs):
        return learner(*args, graph_reuse=archive, graph_renewal=renew, require_cues=require_cues, **kwargs)

    def monitor(*args, **kwargs):
        return renewal(*args, cue_watch=cue_watch, motion_watch=motion_watch, **kwargs)

    with patch.multiple(graph.previous, Learner=build, restore=controller,
                        CountRenewal=monitor if renew else graph.PREVIOUS_RENEWAL):
        return graph.previous.run(world, reference, seed, floor, score, archive=True, renew=True)
