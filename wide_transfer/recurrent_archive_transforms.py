"""Propose local transformations of an earlier controller after withdrawal."""

from dataclasses import dataclass
from itertools import combinations
from random import Random
from statistics import mean
from weakref import WeakKeyDictionary

from wide_transfer import recurrent_feedback_expansion as reached
from wide_transfer import recurrent_randomized_service as service
from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.recurrent_context_transfer_evaluation import EARLY_CONTEXT
from wide_transfer.recurrent_option_learning import MIN_GAIN, pressures
from wide_transfer.reset_receipt_development import authenticated_reset
from wide_transfer.transport_learner import CheckedTrials


SCOUT_RESETS, CHECK_RESETS = 4, 8
RETAINED_GAIN = .95


@dataclass
class Archive:
    rules: tuple
    ordinary_gain: float
    inspected: bool = False


def variants(rules, allowed, fallback):
    """Retain the archived observations and change only the executed decisions."""
    candidates = [rules]
    for first, second in combinations((command for command in allowed if command != fallback), 2):
        exchange = {first: second, second: first}
        candidates.append(tuple((key, tuple(exchange.get(command, command) for command in program))
                                for key, program in rules))
    if all(key[0] in (service.TAG, EARLY_CONTEXT) for key, _ in rules):
        candidates.append(tuple(sorted(((*key[:-1], not key[-1]), program) for key, program in rules)))
    rotated = tuple((key, (*program[1:], program[0]) if len(program) > 1 else program) for key, program in rules)
    candidates.append(rotated)
    return tuple(dict.fromkeys(candidates))


class Replay:
    """Use earlier approved policies as candidates and meter the new evidence separately."""

    def __init__(self, admit):
        self.admit = admit
        self.archives = WeakKeyDictionary()

    def remember(self, world, reader, reference, capability, proposal, floor, score, seed, minimum=None, *, reset):
        active, receipt = self.admit(world, reader, reference, capability, proposal, floor, score, seed, minimum, reset=reset)
        if active is not None:
            mode = capability.catalogue.ordinary
            outcomes = [raw for choice, raw, _, _ in receipt['entry_evidence'] if choice == mode]
            previous = self.archives.get(world)
            inspected = previous is not None and previous.rules == proposal[2] and previous.inspected
            self.archives[world] = Archive(proposal[2], mean(outcomes)-floor, inspected)
        return active, receipt

    def scout(self, world, reference, capability, floor, score, seed, archive, candidates, evidence):
        reader = CheckedTrials(EvidenceEpisodes(world, world.read_before_action))
        mode = capability.catalogue.ordinary
        horizon = reader.interface.horizon
        actors = [service.control(reference, horizon, rules, evidence=True) for rules in candidates]
        active = list(range(len(candidates)))
        observed = [[] for _ in candidates]
        rejected = 0
        threshold = max(MIN_GAIN, RETAINED_GAIN*archive.ordinary_gain)
        order = Random(f'archive-repair-selection:{seed}')

        def read(index, stage, selected_mode=mode):
            _, raw, charge, verified = authenticated_reset(world, reader, actors[index], selected_mode, floor, score)
            evidence.append((stage, index, selected_mode, raw, charge, verified))
            if not verified:
                raise reached.UnverifiedReset
            return raw

        for _ in range(SCOUT_RESETS):
            order.shuffle(active)
            survivors = []
            for index in active:
                raw = read(index, 'scout')
                if raw >= floor:
                    observed[index].append(raw)
                    survivors.append(index)
                else:
                    rejected += 1
            active = survivors
        eligible = [index for index in active if mean(observed[index])-floor >= threshold]
        if not eligible:
            return (), rejected, False
        winner = max(eligible, key=lambda index: (mean(observed[index]), -index))
        confirmed = []
        for _ in range(CHECK_RESETS):
            raw = read(winner, 'confirm')
            if raw < floor:
                return (), rejected+1, False
            confirmed.append(raw)
        gain = mean(confirmed)-floor
        if gain < threshold:
            return (), rejected, False
        rules = candidates[winner]
        modes = [stress for stress in pressures(capability) if stress != mode] * service.PRESSURE_RESETS
        Random(f'archive-repair-pressure:{seed}').shuffle(modes)
        for stress in modes:
            if read(winner, 'pressure', stress) < floor:
                return (), rejected+1, True
        return ((gain, 'archived-recheck' if winner == 0 else 'archived-transform', rules),), rejected, False

    def build(self, world, reference, capability, deadline, seed, floor, score, *, transform):
        archive = self.archives.get(world)
        if archive is None or archive.inspected:
            return service.build(world, reference, capability, deadline, seed, floor, score)

        start = world.spent
        candidates = variants(archive.rules, capability.allowed_commands, reference.fallback) if transform else (archive.rules,)
        cap = world.interface.horizon+1
        pressure = (len(pressures(capability))-1)*service.PRESSURE_RESETS
        reserve = (SCOUT_RESETS*len(candidates)+CHECK_RESETS+pressure)*cap
        if start+reserve > deadline:
            return service.build(world, reference, capability, deadline, seed, floor, score)
        archive.inspected = True
        evidence = []
        log = dict(start=start, global_charge=0, scope_charge=0, archive_candidates=len(candidates), archive_vetoes=0,
                   archive_pressure_veto=False, archive_selected=False, archive_changed=False, archive_evidence=evidence)
        try:
            new, vetoes, pressure_veto = self.scout(world, reference, capability, floor, score, seed, archive, candidates, evidence)
        except reached.UnverifiedReset:
            return (), 'mode_mismatch', dict(log, fit_charge=world.spent-start, archive_charge=world.spent-start)
        charged = world.spent-start
        log.update(archive_vetoes=vetoes, archive_pressure_veto=pressure_veto, archive_charge=charged,
                   archive_selected=bool(new), archive_changed=bool(new and new[0][2] != archive.rules))
        if new:
            return new, 'complete', dict(log, fit_charge=charged)

        choices, status, fitting = service.build(world, reference, capability, deadline, seed, floor, score)
        fitting.update({key: value for key, value in log.items() if key.startswith('archive_')})
        fitting.update(start=start, fit_charge=fitting['fit_charge']+charged)
        return choices, status, fitting
