"""Check coordinated producer and response remaps after a binding screen fails."""

from contextlib import contextmanager
from dataclasses import astuple, replace
from unittest.mock import patch

from wide_transfer import persistent_report_filter as filter_model
from wide_transfer import persistent_report_portfolio as previous


base = previous.base
BASE_VERIFY = base.Evaluation.verify_coherent_attempt


def producer_candidates(rules, allowed):
    (tag, mode, routes), empty = rules[0]
    encoded, bindings = routes[0][1]
    source = filter_model.Source(*encoded)
    known = {command for row in bindings for command in row}
    if source.producer not in allowed or not known <= set(allowed):
        return ()
    candidates = []
    for command in sorted(known - {source.producer}):
        exchange = {source.producer: command, command: source.producer}
        mapping = tuple(tuple(exchange.get(response, response) for response in row) for row in bindings)
        program = astuple(replace(source, producer=command)), mapping
        updated = tuple((label, program) for label, _ in routes)
        candidates.append((((tag, mode, updated), empty),))
    return tuple(candidates)


class Repair(base.Repair):
    def propose(self, propose, world, reference, capability, deadline, seed, floor, score):
        args = propose, world, reference, capability, deadline, seed, floor, score
        saved = self.archives.get(world)
        if saved is None or saved.inspected or saved.rules[0][0][1] != previous.MODE:
            return super().propose(*args)

        original_screen = base.archive.archive_screen
        original_fit = base.focused.fit
        inspected = False

        def watch_screen(*values, **options):
            nonlocal inspected
            inspected = True
            return original_screen(*values, **options)

        def rebind(native, baseline, current_capability, current_floor, payout, identifier, end, arm):
            if not inspected:
                return original_fit(native, baseline, current_capability, current_floor, payout, identifier, end, arm)
            choices = producer_candidates(saved.rules, current_capability.allowed_commands)
            reserve = len(choices) * base.archive.TRIALS * (native.interface.horizon + 1)
            start = native.spent
            if not choices or start + reserve > end:
                return original_fit(native, baseline, current_capability, current_floor, payout, identifier, end, arm)
            trials = original_screen(native, baseline, current_capability, f'{identifier}:producer', current_floor,
                                     payout, choices)
            used = native.spent - start
            if used != sum(charge for _, _, charge, _ in trials):
                raise ValueError('producer alternatives need authenticated local charges')
            valid = len(trials) == len(choices)*base.archive.TRIALS and all(ok and value >= current_floor
                                                                           for _, value, _, ok in trials)
            selected = base.archive.select(trials, len(choices), current_floor, saved.ordinary_gain)
            record = dict(resets=trials, selected=selected, charge=used)
            if selected is not None or not valid:
                rules = choices[selected] if valid else ()
                return rules, dict(valid=valid, charge=used, producer_repair=record)
            rules, fit = original_fit(native, baseline, current_capability, current_floor, payout, identifier, end, arm)
            return rules, dict(fit, charge=used + fit['charge'], producer_repair=record)

        with patch.object(base.archive, 'archive_screen', watch_screen), patch.object(base.focused, 'fit', rebind):
            return super().propose(*args)


def verify_coherent_attempt(attempt, capability, floor, cap, seed, saved, anchor, inspected):
    BASE_VERIFY(attempt, capability, floor, cap, seed, saved, anchor, inspected)
    fit = attempt['fitted']
    proof = fit.get('coherent_fit', {}).get('producer_repair')
    if proof is None:
        return
    if saved is None or saved[0][0][1] != previous.MODE or fit.get('coherent_repair', {}).get('selected') is not None:
        raise ValueError('producer repair must follow a failed archived report binding')
    if 'coherent_repair' not in fit:
        raise ValueError('producer repair requires a completed initial screen')
    bank = producer_candidates(saved, capability.allowed_commands)
    order = tuple(base.archive.assignments(len(bank), f'{seed}:producer'))
    trials = proof['resets']
    valid = all(1 <= charge <= cap and 0. <= raw <= 1. and type(ok) is bool for _, raw, charge, ok in trials)
    if (not trials or not valid or tuple(index for index, _, _, _ in trials) != order[:len(trials)]
            or any(not ok or raw < floor for _, raw, _, ok in trials[:-1])):
        raise ValueError('producer candidates must use the registered authenticated assignment')
    selected = base.archive.select(trials, len(bank), floor, anchor)
    if (proof['selected'] != selected or proof['charge'] != sum(item[2] for item in trials)
            or proof['charge'] > fit['coherent_fit']['charge']
            or selected is not None and bank[selected] != attempt['rules']):
        raise ValueError('producer repair did not reproduce from its charged trials')


@contextmanager
def configured():
    with (previous.configured(), patch.object(base, 'Repair', Repair),
          patch.object(base.Evaluation, 'verify_coherent_attempt', staticmethod(verify_coherent_attempt))):
        yield
