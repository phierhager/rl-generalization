"""Shorten protected repair with archived programs and checked action readbacks."""

from dataclasses import dataclass, replace
from random import Random
from statistics import mean
from unittest.mock import patch

from wide_transfer import live_complete_program_discovery as prior
from wide_transfer import sparse_command_readback as scopes


ALARM = 'complete_program_readback_invalid'
ROUTES, REPEATS, CONFIRM = 3, 2, 3
RETENTION = .90
programs, live = prior.programs, prior.live


@dataclass(frozen=True)
class Archive:
    rules: tuple
    ranked: tuple
    gain: float
    readback: object = None


def history(trial):
    words, commands = programs.evidence_selected_control.words_and_commands(trial, include_terminal=True)
    return words[:-1], commands


def captured(trials, records):
    sample = trials.sample

    def collect(actor, stage):
        result = sample(actor, stage)
        if result is not None:
            trial, score = result
            records.append((stage, actor.base, (score - trials.floor) / (1. - trials.floor), history(trial)))
        return result

    return patch.object(trials, 'sample', collect)


def fit_archive(rules, records):
    family, _, _, _ = rules[0][0][2]
    sweep = [record for record in records if record[0] == 'complete_program_sweep']
    ranks = sorted(sweep, key=lambda record: (-record[2], record[1].default))
    probes = tuple(record[3] for record in records if record[0] != 'complete_program_selection')
    if family == prior.NATIVE:
        readback = scopes.checked_fit(probes, programs.PublicCribbage.options, scopes.fit_affine)
    else:
        readback = scopes.checked_fit(probes, programs.COMMANDS, scopes.fit_mask)
    return Archive(rules, tuple(record[1].default for record in ranks), 0., readback)


def sample(trials, actor, stage):
    return programs.episode(trials, actor, stage)


def rebind_label(index, mapping):
    commands = programs.PublicCribbage.options
    translate = dict(mapping)
    variants = programs.PROGRAMS[prior.NATIVE]
    return variants.index(tuple(commands.index(translate[commands[choice]]) for choice in variants[index]))


def rebind(actor, mapping):
    return programs.Program(actor.family, actor.aligned, rebind_label(actor.default, mapping),
                            ((group, rebind_label(index, mapping)) for group, index in actor.assignment.items()),
                            actor.fallback)


def current_readback(trials, reference, archive, seed):
    family = prior.NATIVE
    commands = programs.PublicCribbage.options
    variants = programs.PROGRAMS[family]
    records = []
    schedule = list(range(len(commands)))
    Random(f'{seed}:complete-readback').shuffle(schedule)
    with captured(trials, records):
        for opening in schedule:
            program = programs.Program(family, False, variants.index((opening, 0)), (), reference.fallback)
            for _ in range(REPEATS):
                if sample(trials, program, 'archive_readback_fit') is None:
                    return None, None
    model = scopes.checked_fit(tuple(record[3] for record in records), commands, scopes.fit_affine)
    return (model, archive.readback.alignment(model)) if model is not None else (None, None)


def shortlist(trials, reference, archive, seed, *, remap):
    family, aligned, default, assignments = archive.rules[0][0][2]
    incumbent = programs.Program(family, aligned, default, assignments, reference.fallback)
    current, binding = archive.readback, None
    transported = False
    if family == prior.NATIVE and remap and current is not None:
        if trials.available() < 3 * REPEATS + CONFIRM:
            return None, current, dict(reason='budget', checked=0)
        current, binding = current_readback(trials, reference, archive, seed)
        if binding is None:
            return None, current, dict(reason='readback', checked=0)
        transported = any(old != new for old, new in binding)
    if transported:
        offered = [rebind(incumbent, binding)]
    else:
        offered = [incumbent]
        offered.extend(programs.Program(family, aligned, choice, (), reference.fallback)
                       for choice in archive.ranked if choice != default or assignments)
    unique = {actor.specification(live.core.TAG): actor for actor in offered}
    bank = list(unique.values())[:ROUTES]
    comparisons = REPEATS if len(bank) > 1 else 0
    if trials.available() < comparisons * len(bank) + CONFIRM:
        return None, current, dict(reason='budget', checked=0)
    scores = [[] for _ in bank]
    random = Random(f'{seed}:archive-program-order')
    for _ in range(comparisons):
        order = list(range(len(bank)))
        random.shuffle(order)
        for index in order:
            checked = sample(trials, bank[index], 'archive_program_ranking')
            if checked is None:
                return None, current, dict(reason='scope', checked=0)
            scores[index].append(checked[1])
    ranked = tuple(mean(row) for row in scores) if comparisons else ()
    selected = max(range(len(bank)), key=lambda index: (ranked[index], -index)) if ranked else 0
    tests = []
    for _ in range(CONFIRM):
        checked = sample(trials, bank[selected], 'archive_program_confirmation')
        if checked is None:
            return None, current, dict(reason='scope', checked=len(bank))
        tests.append(checked[1])
    mean_gain = mean(tests)
    accepted = mean_gain >= max(programs.SCREEN_GAIN, RETENTION * archive.gain)
    notes = dict(reason='offered' if accepted else 'gain', checked=len(bank), selected=selected, gain=mean_gain,
                 binding=binding, transported=transported, ranked=ranked)
    return bank[selected] if accepted else None, current, notes


class Attempt(prior.Attempt):
    def __init__(self, *args, watch_readback, **kwargs):
        super().__init__(*args, aligned=True, **kwargs)
        self.watch_readback = watch_readback
        self.program_archive, self.pending_archive = None, None

    def admitted(self, active, candidate, proof, ordinary, floor):
        super().admitted(active, candidate, proof, ordinary, floor)
        if self.pending_archive is not None and self.pending_archive.rules == candidate[2]:
            values = [raw for mode, raw, _, valid in proof['entry_evidence'] if mode == ordinary and valid]
            if not values:
                raise ValueError('a learned archive requires authenticated ordinary admission outcomes')
            self.program_archive = replace(self.pending_archive, gain=(mean(values) - floor) / (1. - floor))
            self.pending_archive = None

    def propose(self, trials, reference, commands, seed):
        start = trials.world.spent
        archive = self.program_archive
        notes = None
        self.pending_archive = None
        if archive is not None:
            actor, readback, notes = shortlist(trials, reference, archive, seed, remap=self.watch_readback)
            if actor is not None:
                self.attempts += 1
                rules = actor.specification(live.core.TAG)
                rank = (tuple(rebind_label(label, notes['binding']) for label in archive.ranked)
                        if notes['transported'] else archive.ranked)
                self.pending_archive = Archive(rules, rank, notes['gain'], readback)
                measured = trials.floor + (1. - trials.floor) * notes['gain']
                self.events.append(dict(start=start, mode=programs.MODE, accepted=True, source=False, coherent=False,
                                        binding=False, matches=0, charge=trials.world.spent - start,
                                        measured=(('archived', measured),), archive_program=notes))
                return rules, 'group_screen_archived_complete_program'
            if not trials.clean:
                self.attempts += 1
                self.events.append(dict(start=start, mode=programs.MODE, accepted=False, source=False, coherent=False,
                                        binding=False, matches=0, charge=trials.world.spent - start,
                                        measured=(), archive_program=notes))
                return (), 'archive_program_scope_unverified'
        records, before = [], len(self.events)
        with captured(trials, records):
            rules, status = super().propose(trials, reference, commands, seed)
        if len(self.events) > before:
            event = self.events[-1]
            event.update(start=start, charge=trials.world.spent - start)
            if notes is not None:
                event['archive_program'] = notes
            if rules and event.get('complete_program'):
                self.pending_archive = fit_archive(rules, records)
                event['checked_readback'] = self.pending_archive.readback is not None
        return rules, status


def observe_readback(original, notifications, *, withdraw):
    def monitor(batch, method):
        base = original(batch, method)

        def factory(frame, clock):
            class Renewal(base(frame, clock)):
                previous, errors, detected = None, 0, False

                def pair_wrapper(self, pair):
                    wrapped = super().pair_wrapper(pair)

                    def observe(native, checked, reference, candidate, mode, order, score, floor):
                        self.detected = False
                        result = wrapped(native, checked, reference, candidate, mode, order, score, floor)
                        trial, value, retreat, _, tickets = result
                        archive = method.program_archive
                        if (archive is None or archive.readback is None or trial is None or retreat is None
                                or value < floor or mode != self.capability.catalogue.ordinary
                                or len(tickets) != 2 or not all(verified for _, verified in tickets)
                                or len(trial.trace) < checked.interface.horizon - 1 or not trial.trace[-1][2].done):
                            return result
                        if candidate is not self.previous:
                            self.previous, self.errors = candidate, 0
                        agrees = archive.readback.agrees((history(trial),))
                        self.errors = 0 if agrees else self.errors + 1
                        self.detected = self.errors >= 2
                        notifications.append((native.spent, agrees, self.detected))
                        return result

                    return observe

                def watch_type(self, base_watch):
                    watch, renewal = super().watch_type(base_watch), self

                    class Watch(watch):
                        def alarm(self, candidate, baseline):
                            cause = super().alarm(candidate, baseline)
                            return ALARM if cause is None and withdraw and renewal.detected else cause

                    return Watch

            return Renewal

        return factory

    return monitor
