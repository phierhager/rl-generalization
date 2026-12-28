"""Recheck take-away conventions and test delayed faults during service."""

from functools import partial
from random import Random

from wide_transfer import command_pair_pressure_development as probes
from wide_transfer import cyclic_motion_service as cycle
from wide_transfer import public_graph_program_service as previous
from wide_transfer import public_takeaway_program as game


SOURCE = 32


def restore(reference, horizon, rules, *, evidence=False):
    builder = game.restore if rules[0][0][0] == game.TAG else previous.restore
    return builder(reference, horizon, rules, evidence=evidence)


class Learner(cycle.Learner):
    def admitted(self, candidate, proof, ordinary, floor):
        super().admitted(candidate, proof, ordinary, floor)
        if candidate[2][0][0][0] == game.TAG:
            self.graph_archive = candidate[2]

    def fit(self, world, reference, capability, deadline, seed, floor, score):
        if getattr(self.renewal, 'fault_seen', False):
            report = dict(route='command_pair_pressure_loss', source=(), start=world.spent, fit_charge=0)
            return (), 'complete', report
        options, status, details = super().fit(world, reference, capability, deadline, seed, floor, score)
        if options and options[0][2][0][0][0] == game.TAG:
            details['route'] = game.TAG
        return options, status, details

    def discover(self, trials, reference, commands, idle, seed, archive):
        prior = archive if archive and archive[0][0][0] == game.TAG else None
        results = dict(graph=False, graph_archive='unresolved' if prior else None, graph_tested=0)
        if len(commands) != 4 or trials.available() < SOURCE + game.SCREEN * 2:
            return (), results
        histories = cycle.sample(trials, reference, commands, seed, SOURCE, 'takeaway_roles')
        fitted = game.identify(histories, commands)
        if prior:
            reverse = prior[0][0][2][2]
            conventions = reverse, not reverse
        else:
            conventions = False, True
        rules = game.choose(trials, reference, fitted, conventions)
        if rules:
            results.update(graph_archive='rebound' if prior else None, graph_tested=1)
        return rules, results


class Renewal(cycle.Renewal):
    """Use either the operating controller or a command-pair circuit on protected resets."""

    def __init__(self, *args, probe_pairs=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.probe_pairs = probe_pairs
        self.fault_seen = False

    def pair_wrapper(self, pair):
        parent = super().pair_wrapper(pair)

        def collect(native, checked, reference, policy, mode, order, score, floor):
            start = self.world.spent
            result = parent(native, checked, reference, policy, mode, order, score, floor)
            if isinstance(getattr(policy, 'base', None), game.Controller):
                if policy is not self.last:
                    self.last, self.through = policy, start
                self.active = checked, policy, score
            return result

        return collect

    def probe(self, number, seed):
        if not self.probe_pairs or self.active is None or not isinstance(getattr(self.active[1], 'base', None), game.Controller):
            return super().probe(number, seed)
        return self.test_circuit(number, seed)

    def test_circuit(self, number, seed):
        checked, policy, score = self.active
        settings = cycle.graph.previous
        service = settings.cue
        limit = service.service.service.TOTAL
        maximum = settings.RENEWAL_CHECKS * (checked.interface.horizon + 1)
        if self.world.spent - self.through < settings.RENEWAL_PERIOD or self.world.spent + maximum > limit:
            return None, False
        capability = self.world.pressure_capability()
        if capability is None or capability != self.capability:
            self.failed = True
            return 'mode_mismatch', False
        catalogue = capability.catalogue
        modes = [mode for mode in catalogue.names if mode != catalogue.ordinary]
        if not modes:
            return None, False
        Random(f'{seed}:count-pressure').shuffle(modes)
        commands = tuple(command for command in capability.allowed_commands if command != policy.fallback)
        trials = cycle.discovery.Trials(self.world, capability, limit, self.world.baseline, score)
        for ordinal in range(settings.RENEWAL_CHECKS):
            mode = modes[(number * settings.RENEWAL_CHECKS + ordinal) % len(modes)]
            probe = probes.Probe(commands, policy.fallback, 'all_pairs',
                                 f'{seed}:circuit:{number}:{ordinal}', checked.interface.horizon)
            actor = cycle.discovery.base.DeadlineController(probe)
            start = self.world.spent
            receipt = service.sequence_probe(trials, actor, mode, commands)
            self.records.append((start, self.world.spent, *receipt))
            _, _, raw, charge, valid = receipt
            if self.world.spent != start + charge or self.world.discovery_scope:
                raise ValueError('charge each authenticated circuit independently of service')
            self.through = self.world.spent
            if not valid:
                self.failed = True
                return 'mode_mismatch', True
            if raw < trials.floor:
                self.fault_seen = True
                return 'command_pair_pressure_loss', True
        return None, True


def run(*args, probe_pairs=False, **kwargs):
    renewal = partial(Renewal, probe_pairs=probe_pairs)
    return cycle.run(*args, **kwargs, learner=Learner, renewal=renewal, controller=restore)
