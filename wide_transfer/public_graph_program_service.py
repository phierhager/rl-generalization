"""Compose, monitor and recertify weighted-graph programs within the portfolio."""

from functools import partial
from unittest.mock import patch

from wide_transfer import aggregate_fragment_fast_repair as fast_fragments
from wide_transfer import aggregate_fragment_service as fragments
from wide_transfer import cyclic_motion_service as cycle
from wide_transfer import public_graph_program as programs


SOURCE, ARCHIVE_SOURCE = 32, 24


def restore(reference, horizon, rules, *, evidence=False):
    if rules[0][0][0] == programs.TAG:
        return programs.restore(reference, horizon, rules, evidence=evidence)
    return fragments.restore(reference, horizon, rules, evidence=evidence)


def rank(options, archived):
    if not archived:
        return options
    _, _, source, target, actions = archived[0][0][2]

    def priority(rules):
        _, _, first, last, binding = rules[0][0][2]
        return (first, last) != (source, target), binding != actions

    return sorted(options, key=priority)


class Learner(fragments.Learner):
    def admitted(self, candidate, proof, ordinary, floor):
        super().admitted(candidate, proof, ordinary, floor)
        if candidate[2][0][0][0] == programs.TAG:
            self.graph_archive = candidate[2]

    def fit(self, world, reference, capability, deadline, seed, floor, score):
        options, status, details = super().fit(world, reference, capability, deadline, seed, floor, score)
        if options and options[0][2][0][0][0] == programs.TAG:
            details['route'] = programs.TAG
        return options, status, details

    def discover(self, trials, reference, commands, idle, seed, archive):
        prior = archive if archive and archive[0][0][0] == programs.TAG else None
        source, info = [], None
        if prior:
            source = list(cycle.sample(trials, reference, commands, seed, ARCHIVE_SOURCE, 'graph_program_archive'))
            info = dict(graph=False, graph_tree=False, graph_archive='unresolved', graph_tested=0)
        else:
            histories = cycle.interventions.histories

            def keep(reader, actor, count, stage):
                records = histories(reader, actor, count, stage)
                if stage == 'graph_source':
                    source.extend(records)
                return records

            with patch.object(cycle.interventions, 'histories', keep):
                rules, info = super().discover(trials, reference, commands, idle, seed, archive)
            if rules or info.get('graph_frame') or not trials.clean:
                return rules, info
        paths = tuple(words for words, _ in source)
        if programs.frame(paths) is None:
            if prior and trials.clean:
                return super().discover(trials, reference, commands, idle, seed, None)
            return (), info
        if not prior and len(source) < SOURCE:
            more = cycle.sample(trials, reference, commands, seed, SOURCE - len(source), 'graph_program_frame')
            paths += tuple(words for words, _ in more)
        active = tuple(command for command in commands if command != idle)
        options, evidence = programs.candidates(paths, active, seed)
        rules, checked = programs.choose(trials, reference, rank(options, prior))
        info.update(graph_tested=info['graph_tested'] + checked, preview_frame=evidence['frame'],
                    preview_codecs=evidence['codecs'], preview_probes=checked)
        if rules and prior:
            info['graph_archive'] = 'rebound'
        return rules, info


class Renewal(fragments.Renewal):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.preview_misses = 0

    def pair_wrapper(self, pair):
        parent = super().pair_wrapper(pair)

        def collect(native, checked, reference, policy, mode, order, score, floor):
            start = self.world.spent
            result = parent(native, checked, reference, policy, mode, order, score, floor)
            controller = getattr(policy, 'base', None)
            if isinstance(controller, programs.Controller):
                if policy is not self.last:
                    self.last, self.through = policy, start
                    self.preview_misses = 0
                self.active = checked, policy, score
                trial, _, baseline, _, receipts = result
                if (self.motion_watch and trial is not None and baseline is not None
                        and mode == self.capability.catalogue.ordinary and all(valid for _, valid in receipts)):
                    words, _ = cycle.discovery.words_and_commands(trial)
                    self.preview_misses = 0 if programs.valid_preview(words, controller) else self.preview_misses + 1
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
                if renewal.preview_misses >= 2:
                    renewal.preview_misses = 0
                    return 'checked_graph_preview_changed'
                return None

        return Watch


run = partial(cycle.run, learner=Learner, renewal=Renewal, controller=restore)


class CheckedPortfolio(Learner, fast_fragments.Learner):
    """Retain the graph compiler and check small fragment transformations first."""


run_checked = partial(cycle.run, learner=CheckedPortfolio, renewal=Renewal, controller=restore)
