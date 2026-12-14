"""Use protected public graph discovery and archived executable compositions."""

from itertools import product
from unittest.mock import patch

from wide_transfer import evidence_selected_control as discovery
from wide_transfer import public_frame_partition as frames
from wide_transfer import public_ordered_composition as composition
from wide_transfer import public_segment_count_transfer as previous


ARCHIVE_SOURCE = 12
PREVIOUS_RESTORE, PREVIOUS_RENEWAL = previous.restore, previous.CountRenewal


def restore(reference, horizon, rules, *, evidence=False):
    if rules[0][0][0] == composition.TAG:
        return composition.restore(reference, horizon, rules, evidence=evidence)
    return PREVIOUS_RESTORE(reference, horizon, rules, evidence=evidence)


def complete_history(paths, rules):
    start, stop, slots, _, body, _, _ = rules[0][0][2]
    role = dict(body)
    expected = set(role.values())
    period = len(expected)
    if not paths or not period or (stop - start) % period or any(len(path) <= stop for path in paths):
        return False
    for time, pair in slots:
        if any({path[time] for path in paths[fold::2]} != set(pair) for fold in (0, 1)):
            return False
    for path in paths:
        for time in range(start, stop, period):
            words = path[time:time + period]
            if {role.get(word) for word in words} != expected:
                return False
    return True


def archived_bank(rules, legal):
    start, stop, slots, assignments, body, drives, finish = rules[0][0][2]
    if not set(drives) <= set(legal):
        return []
    final_commands = [action for action in (finish, *legal) if action in legal and action not in drives]
    bank = []
    for final, flip_anchor, flip_links in product(dict.fromkeys(final_commands), (False, True), (False, True)):
        desired = []
        for index, ((_, alternatives), selected) in enumerate(zip(slots, assignments, strict=True)):
            change = flip_anchor if index == 0 else flip_links
            desired.append(next(word for word in alternatives if word != selected) if change else selected)
        model = start, stop, slots, tuple(desired), body, drives, final
        bank.append((((composition.TAG, 'learned_roles', model), ()),))
    return bank


class Learner(previous.Learner):
    def __init__(self, *args, graph_reuse, graph_renewal, **kwargs):
        super().__init__(*args, **kwargs)
        self.graph_reuse, self.graph_renewal = graph_reuse, graph_renewal
        self.graph_archive = None

    def admitted(self, candidate, proof, ordinary, floor):
        super().admitted(candidate, proof, ordinary, floor)
        rules = candidate[2]
        self.graph_archive = rules if rules[0][0][0] == composition.TAG else None

    def discover(self, trials, reference, commands, idle, seed, archive):
        exploration = discovery.base.exploration
        scout = discovery.base.DeadlineController(exploration.Nonrepeating(
            commands, fallback=reference.fallback, seed=f'{seed}:graph-source'))
        first = ARCHIVE_SOURCE if archive else composition.SOURCE
        source = trials.gather(scout, first, 'graph_source')
        histories = tuple(discovery.words_and_commands(trial) for trial, _ in source)
        info = dict(graph=False, graph_archive='unresolved' if archive else None, graph_tested=0)
        if archive and len(histories) == first and complete_history([path for path, _ in histories], archive):
            rules, tested, positives = composition.select(trials, reference, archived_bank(archive, commands))
            info.update(graph_tested=tested, graph_positive=positives, graph_archive='rebound' if rules else 'unresolved')
            if rules:
                return rules, info

        remaining = composition.SOURCE - len(source)
        if not trials.clean or trials.available() < remaining + composition.RESPONSE + composition.CONFIRMATIONS + 1:
            return (), info
        if remaining:
            source.extend(trials.gather(scout, remaining, 'graph_source'))
            histories = tuple(discovery.words_and_commands(trial) for trial, _ in source)
        model = frames.fit(tuple(path for path, _ in histories)) if len(histories) == composition.SOURCE else ()
        if not model:
            return (), info
        probe = discovery.base.DeadlineController(exploration.Uniform(
            commands, fallback=reference.fallback, seed=f'{seed}:graph-intervention'))
        assignments = trials.gather(probe, composition.RESPONSE, 'graph_intervention')
        if len(assignments) != composition.RESPONSE:
            return (), info
        responses = tuple(discovery.words_and_commands(trial) for trial, _ in assignments)
        bank, evidence = composition.nominate(histories, responses, commands, idle, f'{seed}:graph-bank', model=model)
        rules, tested, positives = composition.select(trials, reference, bank)
        info.update(evidence, graph_tested=info['graph_tested'] + tested,
                    graph_positive=info.get('graph_positive', 0) + positives)
        return rules, info

    def fit(self, world, reference, capability, deadline, seed, floor, score):
        self.rebound = ()
        if self.renewal.failed or self.previous and self.graph_archive is None:
            return super().fit(world, reference, capability, deadline, seed, floor, score)
        start = world.spent
        trials = discovery.Trials(world, capability, deadline, floor, score)
        archive = self.graph_archive if self.graph_reuse else None
        allowance = composition.CONFIRMATIONS + 1 + (ARCHIVE_SOURCE if archive else composition.SOURCE + composition.RESPONSE)
        commands = tuple(sorted(set(capability.allowed_commands) - {reference.fallback}))
        if len(commands) < 2 or trials.available() < allowance:
            return super().fit(world, reference, capability, deadline, seed, floor, score)
        with patch.object(world, 'discovery_scope', True):
            rules, info = self.discover(trials, reference, commands, capability.substitute, seed, archive)
        if rules:
            options, status = discovery.proposal(rules), 'complete'
            details = dict(route=composition.TAG, source=())
            if self.graph_renewal and info['graph_archive'] == 'rebound':
                self.rebound = rules
        elif trials.clean:
            options, status, details = super().fit(world, reference, capability, deadline, seed, floor, score)
        else:
            options, status = (), 'mode_mismatch'
            details = dict(route=composition.TAG, source=())
        evidence = (*trials.receipts, *details['source'])
        charge = world.spent - start
        if charge != sum(entry[2] for entry in evidence) or world.spent > deadline or world.discovery_scope:
            raise ValueError('charge all graph and predecessor fitting evidence under discovery scope')
        details.update(info, source=evidence, start=start, fit_charge=charge)
        return options, status, details


class GraphRenewal(PREVIOUS_RENEWAL):
    def pair_wrapper(self, pair):
        existing = super().pair_wrapper(pair)

        def collect(native, checked, reference, policy, mode, order, score, floor):
            start = self.world.spent
            result = existing(native, checked, reference, policy, mode, order, score, floor)
            if isinstance(getattr(policy, 'base', None), composition.Controller):
                if policy is not self.last:
                    self.last, self.through = policy, start
                self.active = checked, policy, score
            return result

        return collect


def run(world, reference, seed, floor, score, *, archive, renew):
    def build(*args, **kwargs):
        return Learner(*args, graph_reuse=archive, graph_renewal=renew, **kwargs)

    with patch.multiple(previous, Learner=build, restore=restore,
                        CountRenewal=GraphRenewal if renew else PREVIOUS_RENEWAL):
        return previous.run(world, reference, seed, floor, score, archive=True, renew=True)
