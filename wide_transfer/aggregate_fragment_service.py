"""Discover and re-audit fragment decisions under the protected portfolio."""

from functools import partial
from statistics import mean
from unittest.mock import patch

from wide_transfer import aggregate_fragment_credit as fragments
from wide_transfer import cyclic_motion_fast_repair as accelerated
from wide_transfer import cyclic_motion_service as cycle


DISCOVERY, ARCHIVE_SOURCE, ARCHIVE_TRAIN, ARCHIVE_VALIDATION = 36, 12, 40, 12
TRAIN, VALIDATION, CHECK = 120, 32, 6


def restore(reference, horizon, rules, *, evidence=False):
    if rules[0][0][0] == fragments.TAG:
        return fragments.restore(reference, horizon, rules, evidence=evidence)
    return cycle.restore(reference, horizon, rules, evidence=evidence)


def learn(trials, reference, plan, options, seed, *, train, validation):
    if len(options) < 3 or trials.available() < train + validation:
        return ()
    policy = cycle.discovery.base.DeadlineController(fragments.Controller(reference, plan, (), True,
                                                                           assignment=options, seed=f'{seed}:assign'))
    samples = trials.gather(policy, train + validation, 'fragment_credit')
    contexts = tuple(fragments.recorded(plan, options, trial) for trial, _ in samples)
    if len(contexts) != train + validation or not all(contexts):
        return ()
    values = tuple((raw - trials.floor) / (1. - trials.floor) for _, raw in samples)
    pooled, base_error = fragments.fit(contexts, values, plan, options, contextual=False, training=train)
    contextual, error = fragments.fit(contexts, values, plan, options, contextual=True, training=train)
    return contextual if error < base_error and error <= .90 * base_error else pooled


def archived_options(prior, commands, idle, plan):
    _, mappings = prior[0][0][2]
    lengths = sorted({length for _, (_, length) in mappings if 0 < length < plan.period - 1})
    return (fragments.REFERENCE, *((action, length) for action in commands if action not in (idle, plan.latch)
                                    for length in lengths))


def confirms(trials, reference, rules):
    if not rules:
        return False
    policy = restore(reference, trials.span - 1, rules, evidence=True)
    evidence = trials.gather(policy, CHECK, 'fragment_archive_gain')
    return len(evidence) == CHECK and mean(raw for _, raw in evidence) >= trials.floor + .80 * (1. - trials.floor)


class Learner(accelerated.Learner):
    def admitted(self, candidate, proof, ordinary, floor):
        super().admitted(candidate, proof, ordinary, floor)
        if candidate[2][0][0][0] == fragments.TAG:
            self.graph_archive = candidate[2]

    def fit(self, world, reference, capability, deadline, seed, floor, score):
        options, status, details = super().fit(world, reference, capability, deadline, seed, floor, score)
        if options and options[0][2][0][0][0] == fragments.TAG:
            details['route'] = fragments.TAG
        return options, status, details

    def rebind_fragments(self, trials, reference, plan, prior, commands, idle, seed):
        options = archived_options(prior, commands, idle, plan)
        proposal = learn(trials, reference, plan, options, seed, train=ARCHIVE_TRAIN, validation=ARCHIVE_VALIDATION)
        return proposal if confirms(trials, reference, proposal) else ()

    def discover(self, trials, reference, commands, idle, seed, archive):
        prior = archive if archive and archive[0][0][0] == fragments.TAG else None
        source = []
        plan = None
        if prior:
            old_plan, _ = prior[0][0][2]
            source = list(cycle.sample(trials, reference, commands, seed, ARCHIVE_SOURCE, 'fragment_archive_timing'))
            plan = fragments.calendar(source, commands, expected_period=old_plan[1])
            if plan:
                proposal = self.rebind_fragments(trials, reference, plan, prior, commands, idle, seed)
                if proposal:
                    return proposal, dict(graph=False, graph_tree=False, graph_archive='rebound', graph_tested=1,
                                          fragments=True, fragment_archive=True)
            archive = None
        if not plan:
            histories = cycle.interventions.histories

            def keep_source(reader, actor, count, stage):
                result = histories(reader, actor, count, stage)
                if stage == 'graph_source':
                    source.extend(result)
                return result

            with patch.object(cycle.interventions, 'histories', keep_source):
                proposal, info = super().discover(trials, reference, commands, idle, seed, archive)
            if proposal or info['graph_frame'] or not trials.clean:
                return proposal, info
            plan = fragments.calendar(source, commands)
            if plan and len(source) < DISCOVERY:
                remaining = DISCOVERY - len(source)
                more = cycle.sample(trials, reference, commands, seed, remaining, 'fragment_source_validation')
                plan = fragments.calendar(source + list(more), commands, expected_period=plan.period)
        else:
            info = dict(graph=False, graph_tree=False, graph_tested=1, graph_archive='unresolved')
        if not plan or not trials.clean:
            return (), info
        train = min(TRAIN, trials.available() - VALIDATION)
        if train < 64:
            return (), info
        options = fragments.programs(plan, commands, idle)
        proposal = learn(trials, reference, plan, options, seed, train=train, validation=VALIDATION)
        info['fragments'] = bool(proposal)
        return proposal, info


class Renewal(cycle.Renewal):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.fragment_misses = 0

    def pair_wrapper(self, pair):
        parent = super().pair_wrapper(pair)

        def collect(native, checked, reference, policy, mode, order, score, floor):
            start = self.world.spent
            result = parent(native, checked, reference, policy, mode, order, score, floor)
            controller = getattr(policy, 'base', None)
            if isinstance(controller, fragments.Controller):
                if policy is not self.last:
                    self.last, self.through = policy, start
                    self.fragment_misses = 0
                self.active = checked, policy, score
                trial, _, baseline, _, receipts = result
                if (self.motion_watch and trial is not None and baseline is not None
                        and mode == self.capability.catalogue.ordinary and all(valid for _, valid in receipts)):
                    words, _ = cycle.discovery.words_and_commands(trial)
                    missing = any(word not in controller.calendar.cues for word in words[::controller.calendar.period])
                    self.fragment_misses = self.fragment_misses + 1 if missing else 0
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
                if renewal.fragment_misses >= 2:
                    renewal.fragment_misses = 0
                    return 'checked_fragment_cue_changed'
                return None

        return Watch


run = partial(cycle.run, learner=Learner, renewal=Renewal, controller=restore)
