"""Test a learned commitment exchange before refitting an acquired controller."""

from collections import Counter, deque
from random import Random
from statistics import mean
from unittest.mock import patch
from weakref import WeakKeyDictionary

from wide_transfer import acquired_readout_roles as readout, contextual_readout_contrasts as pooled
from wide_transfer import contextual_readout_proposals as contextual
from wide_transfer import readout_alphabet_transport as alphabet
from wide_transfer import readout_history_contrasts as history
from wide_transfer import recurrent_archive_transforms as archive
from wide_transfer import recurrent_randomized_service as service
from wide_transfer import repeated_readout_evidence as repeated
from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.recurrent_feedback_expansion import UnverifiedReset
from wide_transfer.recurrent_option_learning import pressures
from wide_transfer.reset_receipt_development import authenticated_reset
from wide_transfer.timed_readout_portfolio import Portfolio
from wide_transfer.transport_learner import CheckedTrials


TAGS = frozenset((history.TAG, pooled.TAG, repeated.TAG))


def observed_pair(policy, predict):
    actor = policy.base
    commands = Counter()
    contrast = getattr(getattr(actor, 'decide', None), '__self__', None)
    for item in actor.visits:
        if contrast is None:
            commands[item[1]] += 1
        else:
            commands[item.command] += max(.002, abs(predict(contrast, (item,))))
    common = commands.most_common(2)
    if len(common) != 2 or 10 * common[1][1] < commands.total():
        return ()
    return tuple(sorted(command for command, _ in common))


def transposition(rules, commands):
    """Exchange commitment commands while preserving checked producing actions."""
    first, second = commands
    swaps = {first: second, second: first}
    (header, empty), *decisions = rules
    if header[0] in (history.TAG, pooled.TAG):
        coefficients = tuple(sorted(((swaps.get(action, action), key), weight)
                                    for (action, key), weight in header[-1]))
        header = (*header[:-1], coefficients)
        decisions = [(key, tuple(sorted(swaps.get(action, action) for action in values)))
                     for key, values in decisions]
    elif header[0] == repeated.TAG:
        decisions = [(key, tuple(swaps.get(action, action) for action in values)) for key, values in decisions]
    else:
        raise ValueError('command exchange requires a supported readout controller')
    return ((header, empty), *decisions)


class Repair(Portfolio):
    def __init__(self, admit, *, shortlist_only=False, controller=contextual.control, predict=contextual.estimate):
        super().__init__(admit)
        self.shortlist_only = shortlist_only
        self.controller, self.predict = controller, predict
        self.exchanges = WeakKeyDictionary()
        self.profiles = WeakKeyDictionary()
        self.recent = WeakKeyDictionary()

    def note(self, world, trial):
        saved = self.archives.get(world)
        if saved is None or saved.rules[0][0][0] not in alphabet.TAGS:
            return
        _, _, codes, passive, *_ = saved.rules[0][0]
        roles = tuple(readout.Role(*code) for code in codes)
        self.recent.setdefault(world, deque(maxlen=4)).append(alphabet.packet_sequences(trial, roles, frozenset(passive)))

    def remember(self, world, reader, reference, capability, proposal, floor, score, seed, minimum=None, *, reset):
        rules = proposal[2]
        measured = []

        def profile(native, checked, policy, mode, floor, score):
            trial, raw, used, valid = reset(native, checked, policy, mode, floor, score)
            if valid and raw >= floor and mode == capability.catalogue.ordinary and rules[0][0][0] in alphabet.TAGS:
                measured.append(alphabet.packet_sequences(trial, policy.base.roles, policy.base.passive))
            return trial, raw, used, valid

        active, receipt = super().remember(world, reader, reference, capability, proposal, floor, score, seed,
                                           minimum, reset=profile)
        if active is not None:
            policy = active[1]
            self.exchanges[world] = observed_pair(policy, self.predict) if rules[0][0][0] in TAGS else ()
            self.profiles[world] = alphabet.profiles(measured)
            self.recent.pop(world, None)
        return active, receipt

    def relabel(self, world, rules):
        if rules[0][0][0] not in alphabet.TAGS or world not in self.recent:
            return rules, ()
        roles = tuple(readout.Role(*code) for code in rules[0][0][2])
        changes = alphabet.align(roles, self.profiles[world], alphabet.profiles(self.recent[world]))
        if changes and any(source != destination for role in changes for source, destination in role.items()):
            return alphabet.translate(rules, changes), tuple(tuple(sorted(role.items())) for role in changes)
        return rules, ()

    def shortlist(self, world, reference, capability, floor, score, seed, saved, candidates, evidence):
        """Gather proposal evidence before the independent pressure and positive gain audit."""
        reader = CheckedTrials(EvidenceEpisodes(world, world.read_before_action))
        ordinary = capability.catalogue.ordinary
        actors = [service.control(reference, reader.interface.horizon, rules, evidence=True) for rules in candidates]
        active, returns = list(range(len(actors))), [[] for _ in actors]
        order = Random(f'archive-repair-selection:{seed}')
        for _ in range(archive.SCOUT_RESETS):
            order.shuffle(active)
            retained = []
            for index in active:
                _, raw, charge, valid = authenticated_reset(world, reader, actors[index], ordinary, floor, score)
                evidence.append(('scout', index, ordinary, raw, charge, valid))
                if not valid:
                    raise UnverifiedReset
                if raw >= floor:
                    returns[index].append(raw)
                    retained.append(index)
            active = retained
        best = max(active, key=lambda index: (mean(returns[index]), -index), default=None)
        vetoes = len(actors) - len(active)
        if best is None:
            return (), vetoes, False
        gain = mean(returns[best]) - floor
        if gain < max(archive.MIN_GAIN, archive.RETAINED_GAIN * saved.ordinary_gain):
            return (), vetoes, False
        return ((gain, 'archived-readout', candidates[best]),), vetoes, False

    def propose(self, propose, world, reference, capability, deadline, seed, floor, score):
        arguments = world, reference, capability, deadline, seed, floor, score
        saved, pair = self.archives.get(world), self.exchanges.get(world, ())
        if saved is None or saved.inspected:
            return propose(*arguments)
        transported, change = self.relabel(world, saved.rules)
        if pair and not set(pair) <= set(capability.allowed_commands):
            pair = ()
        if not pair and not change:
            return propose(*arguments)
        candidates = (transported, transposition(transported, pair)) if pair else (transported,)
        start = world.spent
        episodes = len(candidates) * archive.SCOUT_RESETS
        if not self.shortlist_only:
            episodes += archive.CHECK_RESETS + (len(pressures(capability)) - 1) * service.PRESSURE_RESETS
        reserve = episodes * (world.interface.horizon + 1)
        if start + reserve > deadline:
            return propose(*arguments)
        saved.inspected = True
        evidence = []
        log = dict(start=start, global_charge=0, scope_charge=0, exchanged_commands=pair,
                   exchange_selected=False, exchange_used=False, exchange_evidence=evidence, exchange_labels=change)
        try:
            assess = self.shortlist if self.shortlist_only else self.scout
            with patch.object(service, 'control', self.controller):
                options, vetoes, pressure_veto = assess(world, reference, capability, floor, score, seed,
                                                       saved, candidates, evidence)
        except UnverifiedReset:
            return (), 'mode_mismatch', dict(log, fit_charge=world.spent - start)
        used = world.spent - start
        log.update(exchange_vetoes=vetoes, exchange_pressure_veto=pressure_veto, exchange_charge=used,
                   exchange_selected=bool(options), exchange_used=bool(options and options[0][2] != transported))
        if options:
            return options, 'complete', dict(log, fit_charge=used)
        options, status, fitted = propose(*arguments)
        details = {key: value for key, value in log.items() if key.startswith('exchange')}
        return options, status, dict(fitted, **details, start=start, fit_charge=fitted['fit_charge'] + used)
