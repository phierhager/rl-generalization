"""Add passive and directly controlled trees to the protected role service."""

from unittest.mock import patch

from wide_transfer import public_graph_transfer as graph_service
from wide_transfer import public_partial_roles as partial
from wide_transfer import public_role_graph as graph
from wide_transfer import public_role_interventions as interventions
from wide_transfer import public_rooted_composition as rooted
from wide_transfer import public_targeted_role_transfer as targeted
from wide_transfer import public_tree_effects as tree


composition, discovery = graph_service.composition, graph_service.discovery
RESTORE_CHAIN = graph_service.restore
RESTORE_ORDERED = composition.restore


def restore(reference, horizon, rules, *, evidence=False):
    if rules[0][0][0] == rooted.TAG:
        return rooted.restore(reference, horizon, rules, evidence=evidence)
    if rules[0][0][0] == composition.TAG:
        return RESTORE_ORDERED(reference, horizon, rules, evidence=evidence)
    return RESTORE_CHAIN(reference, horizon, rules, evidence=evidence)


def compare_bank(trials, reference, bank):
    with patch.object(composition, 'restore', restore):
        return composition.select(trials, reference, bank)


class Learner(targeted.Learner):
    def __init__(self, *args, require_cues=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.require_cues = require_cues

    def admitted(self, candidate, proof, ordinary, floor):
        super().admitted(candidate, proof, ordinary, floor)
        if candidate[2][0][0][0] == rooted.TAG:
            self.graph_archive = candidate[2]

    def fit(self, world, reference, capability, deadline, seed, floor, score):
        options, status, details = super().fit(world, reference, capability, deadline, seed, floor, score)
        if options:
            tag, route, _ = options[0][2][0][0]
            if tag == rooted.TAG:
                details.update(route=tag, tree_mode=route)
        return options, status, details

    def discover(self, trials, reference, commands, idle, seed, archive):
        sampler = discovery.base.exploration
        scout = sampler.Nonrepeating(commands, fallback=reference.fallback, seed=f'{seed}:graph-source')
        initial = graph_service.ARCHIVE_SOURCE if archive else composition.SOURCE
        source = interventions.histories(trials, scout, initial, 'graph_source')
        info = dict(graph=False, graph_archive='unresolved' if archive else None, graph_tested=0,
                    graph_frame=False, graph_path=False, graph_targeted=False, graph_tree=False, root_queries=0)
        if archive and len(source) == initial:
            recent = [path for path, _ in source]
            is_tree = archive[0][0][0] == rooted.TAG
            compatible = rooted.archive_compatible if is_tree else graph_service.complete_history
            if compatible(recent, archive):
                bank = rooted.rebind_bank(archive, commands) if is_tree else graph_service.archived_bank(archive, commands)
                choose = rooted.select_high_payoff if is_tree and archive[0][0][1] == 'root_only' else compare_bank
                rules, tested, positives = choose(trials, reference, bank)
                info.update(graph_tested=tested, graph_positive=positives, graph_archive='rebound' if rules else 'unresolved')
                if rules:
                    return rules, info

        remaining = composition.SOURCE - len(source)
        needed = remaining + composition.RESPONSE + composition.CONFIRMATIONS + 1
        if not trials.clean or trials.available() < needed:
            return (), info
        if remaining:
            source += interventions.histories(trials, scout, remaining, 'graph_source')
        model = partial.fit(tuple(path for path, _ in source)) if len(source) == composition.SOURCE else ()
        if not model:
            return (), info
        info['graph_frame'] = True
        uniform = sampler.Uniform(commands, fallback=reference.fallback, seed=f'{seed}:graph-intervention')
        first = interventions.histories(trials, uniform, composition.RESPONSE // 2, 'role_links')
        if len(first) != composition.RESPONSE // 2:
            return (), info
        links, drives = links_and_drives(model, first, commands)
        slots = graph.early_pairs(source, model[0], model[-1])
        if not slots or not tree.depths(links):
            return (), info
        path = graph.ordered_path(links)
        if not path:
            fitted = tree.Survey(model, links, slots, drives, first, uniform)
            return discover_tree(trials, reference, commands, idle, seed, fitted, info, require_cues=self.require_cues)

        directed = idle in commands and idle not in drives
        probe = interventions.AlternatingRoles(model, path, drives, idle, reference.fallback,
                                               f'{seed}:targeted') if directed else uniform
        second = interventions.histories(trials, probe, composition.RESPONSE // 2, 'role_signs')
        info.update(graph_path=True, graph_targeted=directed)
        if len(second) != composition.RESPONSE // 2:
            return (), info
        bank, evidence = partial.nominate(source, first + second, commands, idle, f'{seed}:graph-bank', model=model,
                                          recover_single=True)
        rules, tested, positives = compare_bank(trials, reference, bank)
        info.update(evidence, graph_tested=info['graph_tested'] + tested,
                    graph_positive=info.get('graph_positive', 0) + positives)
        return rules, info


def links_and_drives(model, first, commands):
    def recorded(rows, frame):
        return partial.response_counts(rows, frame, recover_single=True)

    with patch.object(graph, 'responses', recorded):
        return graph.learn_links(model, first, commands)


def discover_tree(trials, reference, commands, idle, seed, fitted, info, *, require_cues):
    info.update(graph=True, graph_tree=True)
    options = rooted.bank(fitted.model, fitted.links, fitted.slots, fitted.drives, {}, commands, seed, ('root_only',),
                          require_cues=require_cues)
    rules, tests, positives = rooted.select_high_payoff(trials, reference, options)
    info.update(root_queries=tests, graph_tested=info['graph_tested'] + tests,
                graph_positive=info.get('graph_positive', 0) + positives)
    if rules or not trials.clean:
        return rules, info
    cues = tree.resolve(trials, fitted, reference.fallback, commands, idle, seed)
    info.update(supported=len(cues), graph_targeted=idle in commands and idle not in fitted.drives)
    bank = rooted.bank(fitted.model, fitted.links, fitted.slots, fitted.drives, cues, commands, seed, ('all_roles',),
                       require_cues=require_cues)
    rules, tests, positives = compare_bank(trials, reference, bank)
    info.update(graph_tested=info['graph_tested'] + tests, graph_positive=info['graph_positive'] + positives)
    return rules, info


class Renewal(graph_service.GraphRenewal):
    def __init__(self, *args, cue_watch=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.cue_watch, self.cue_misses = cue_watch, 0

    def pair_wrapper(self, pair):
        existing = super().pair_wrapper(pair)

        def collect(native, checked, reference, policy, mode, order, score, floor):
            start = self.world.spent
            result = existing(native, checked, reference, policy, mode, order, score, floor)
            controller = getattr(policy, 'base', None)
            if isinstance(controller, rooted.Controller):
                if policy is not self.last:
                    self.last, self.through = policy, start
                    self.cue_misses = 0
                self.active = checked, policy, score
                if self.cue_watch:
                    self.observe_cues(controller, mode, result)
            return result

        return collect

    def observe_cues(self, controller, mode, result):
        trial, _, baseline, _, receipts = result
        if trial is None or baseline is None or mode != self.capability.catalogue.ordinary:
            return
        if not all(verified for _, verified in receipts):
            return
        words, _ = discovery.words_and_commands(trial, include_terminal=True)
        if all(time < len(words) for time in controller.watch):
            mismatch = any(words[time] not in choices for time, choices in controller.watch.items())
            self.cue_misses = self.cue_misses + 1 if mismatch else 0

    def watch_type(self, watch):
        usual_watch = super().watch_type(watch)
        if not self.cue_watch:
            return usual_watch
        renewal = self

        class Watch(usual_watch):
            def alarm(self, candidate, baseline):
                cause = super().alarm(candidate, baseline)
                if cause is not None:
                    return cause
                if renewal.cue_misses >= 2:
                    renewal.cue_misses = 0
                    return 'checked_role_cue_changed'
                return None

        return Watch


def run(world, reference, seed, floor, score, *, archive, renew, cue_watch=False, require_cues=False):
    def build(*args, **kwargs):
        return Learner(*args, graph_reuse=archive, graph_renewal=renew, require_cues=require_cues, **kwargs)

    def monitored(*args, **kwargs):
        return Renewal(*args, cue_watch=cue_watch, **kwargs)

    renewal = monitored if renew else graph_service.PREVIOUS_RENEWAL
    with patch.multiple(graph_service.previous, Learner=build, restore=restore, CountRenewal=renewal):
        return graph_service.previous.run(world, reference, seed, floor, score, archive=True, renew=True)
