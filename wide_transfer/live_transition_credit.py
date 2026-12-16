"""Add transition-based feedback and authenticated repair to the readout portfolio."""

from itertools import combinations
from random import Random
from statistics import mean
from unittest.mock import patch

from wide_transfer import live_readout_commitments as portfolio
from wide_transfer import live_readout_decision_development as live
from wide_transfer import nonrepeating_transition_credit as exploration
from wide_transfer import protected_transition_credit as credit
from wide_transfer import readout_timing_repair as timing
from wide_transfer import recurrent_archive_transforms as archive
from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.reset_receipt_development import authenticated_reset
from wide_transfer.transport_learner import CheckedTrials


READOUT, COLD, TRANSPORT = 'frozen_readout', 'transition_cold', 'transition_transport'
ARMS = READOUT, COLD, TRANSPORT
BASE_BUILD, BASE_CONTROL = portfolio.build, live.control
MAX_ALTERNATIVES, FINALISTS = 16, 2
CHARGES = 'global_charge', 'scope_charge', 'fit_charge'


def dispatch(reference, horizon, rules, *, evidence=False):
    if rules and rules[0][0][0] == credit.TAG:
        return credit.restore(reference, horizon, rules, evidence=evidence)
    return BASE_CONTROL(reference, horizon, rules, evidence=evidence)


def control(reference, horizon, rules, *, evidence=False):
    with patch.object(live, 'control', dispatch):
        return portfolio.control(reference, horizon, rules, evidence=evidence)


def build(_arm, model, world, reference, capability, deadline, seed, floor, score):
    options, status, fitted = BASE_BUILD(portfolio.PRIMARY, model, world, reference, capability, deadline, seed,
                                        floor, score)
    if options or status != 'complete':
        return options, status, fitted
    start = world.spent
    experience, proof = exploration.collect(world, reference, seed, floor, score, deadline)
    policies, boundaries = exploration.fit(experience)
    rules = policies[credit.LOCALIZED]
    charged = world.spent - start
    invalid = proof['status'] in ('invalid_receipt', 'ordinary_loss', 'assignment_mismatch')
    proposal = ((0., credit.TAG, rules),) if rules and not invalid else ()
    record = dict(fitted, fit_charge=fitted['fit_charge'] + charged,
                  transition_fit=dict(proof, charge=charged, boundaries=boundaries))
    return proposal, 'mode_mismatch' if invalid else 'complete', record


def bank(rules, allowed):
    (tag, mode, labels, table), blank = rules[0]
    present = {action for row in table for action in row if action is not None}
    if not present or not present.issubset(allowed):
        return ()
    candidates = [((), rules)]
    for first, second in combinations(sorted(present), 2):
        mapping = {first: second, second: first}
        mapped = tuple(tuple(mapping.get(action, action) for action in row) for row in table)
        candidates.append(((first, second), (((tag, mode, labels, mapped), blank),)))
    return tuple(candidates) if len(candidates) <= MAX_ALTERNATIVES else ()


def finalists(outcomes):
    return sorted(outcomes, key=lambda index: (-mean(outcomes[index]), index))[:FINALISTS]


def select(outcomes, floor, anchor):
    confirmed = {index: observed for index, observed in outcomes.items() if len(observed) == 2}
    best = min(confirmed, key=lambda index: (-mean(confirmed[index]), index), default=None)
    return best if best is not None and mean(confirmed[best]) - floor >= anchor else None


def screen(world, reference, capability, candidates, seed, floor, score, anchor):
    reader = CheckedTrials(EvidenceEpisodes(world, world.read_before_action))
    ordinary = capability.catalogue.ordinary
    policies = [credit.restore(reference, world.interface.horizon, rules, evidence=True) for _, rules in candidates]
    rng = Random(f'transition-repair-screen:{seed}')
    outcomes, records = {index: [] for index in range(len(policies))}, []
    for stage in (1, 2):
        active = list(outcomes) if stage == 1 else finalists(outcomes)
        rng.shuffle(active)
        for index in active:
            _, raw, charge, approved = authenticated_reset(world, reader, policies[index], ordinary, floor, score)
            records.append((stage, index, raw, charge, approved))
            if not approved or raw < floor:
                return None, tuple(records), False
            outcomes[index].append(raw)
    return select(outcomes, floor, anchor), tuple(records), True


class Repair(timing.Repair):
    def propose(self, propose, world, reference, capability, deadline, seed, floor, score):
        args = world, reference, capability, deadline, seed, floor, score
        saved = self.archives.get(world)
        if saved is None or saved.inspected or saved.rules[0][0][0] != credit.TAG:
            return super().propose(propose, *args)
        candidates = bank(saved.rules, capability.allowed_commands)
        reserve = (len(candidates) + FINALISTS) * (world.interface.horizon + 1)
        start = world.spent
        if not candidates or start + reserve > deadline:
            return propose(*args)
        saved.inspected = True
        target = max(archive.MIN_GAIN, archive.RETAINED_GAIN * saved.ordinary_gain)
        chosen, receipts, valid = screen(world, reference, capability, candidates, seed, floor, score, target)
        used = world.spent - start
        if used != sum(charge for _, _, _, charge, _ in receipts):
            raise ValueError('every protected repair screen must be charged')
        repair = dict(anchor=target, resets=receipts, charge=used, chosen=chosen)
        if not valid or chosen is not None:
            options = ((0., credit.TAG, candidates[chosen][1]),) if valid else ()
            return options, 'complete' if valid else 'mode_mismatch', dict(
                start=start, fit_charge=used, global_charge=0, scope_charge=0, transition_repair=repair)
        options, status, fitted = propose(*args)
        return options, status, dict(fitted, start=start, fit_charge=fitted['fit_charge']+used, transition_repair=repair)


def run(world, reference, seed, floor, score, arm, **kwargs):
    if arm == READOUT:
        return portfolio.run(world, reference, seed, floor, score, portfolio.PRIMARY, **kwargs)
    with (patch.object(portfolio, 'build', build), patch.object(live, 'control', dispatch),
          patch.object(portfolio.timing, 'Repair', Repair if arm == TRANSPORT else timing.Repair)):
        return portfolio.run(world, reference, seed, floor, score, portfolio.PRIMARY, **kwargs)


def verify_screen(repair, archive_rules, allowed, floor, anchor, seed, cap):
    candidates = bank(archive_rules, allowed)
    records = iter(repair['resets'])
    rng = Random(f'transition-repair-screen:{seed}')
    outcomes = {index: [] for index in range(len(candidates))}
    if not candidates or repair['anchor'] != anchor:
        raise ValueError('a credit repair requires its previous admitted gain and allowed commands')
    for stage in (1, 2):
        active = list(outcomes) if stage == 1 else finalists(outcomes)
        rng.shuffle(active)
        for index in active:
            expected, shown, raw, charge, valid = next(records)
            if expected != stage or shown != index or not 0. <= raw <= 1. or not 1 <= charge <= cap:
                raise ValueError('repair evidence must follow its assigned candidate order and interaction cap')
            if not valid or raw < floor:
                if next(records, None) is not None or repair['chosen'] is not None:
                    raise ValueError('a failed ordinary screen must end repair')
                return None, False
            outcomes[index].append(raw)
    chosen = select(outcomes, floor, anchor)
    if next(records, None) is not None or repair['chosen'] != chosen:
        raise ValueError('repair selected a controller unsupported by its new payouts')
    return candidates[chosen][1] if chosen is not None else None, True


def verify_attempts(receipt, capability, floor, cap, seed):
    previous, anchor = None, None
    for index, attempt in enumerate(receipt['attempts']):
        fitted, audit = attempt['fitted'], attempt['audit']
        transition, repair = fitted.get('transition_fit'), fitted.get('transition_repair')
        credit_charge = sum(item['charge'] for item in (transition, repair) if item is not None)
        if credit_charge > sum(fitted[key] for key in CHARGES):
            raise ValueError('all credit fits and rechecks must be included in the attempt charge')
        if transition is not None:
            resets = transition['receipts']
            if transition['charge'] != sum(charge for _, charge, _ in resets) or any(
                    not 1 <= charge <= cap or not 0. <= raw <= 1. for raw, charge, _ in resets):
                raise ValueError('every protected credit reset must retain its metered outcome')
            invalid = (transition['status'] == 'assignment_mismatch'
                       or any(not valid or raw < floor for raw, _, valid in resets))
            if invalid and (audit['status'] != 'mode_mismatch' or attempt['rules'] is not None):
                raise ValueError('invalid credit evidence cannot authorize admission')
        if repair is not None:
            if previous is None or previous[0][0][0] != credit.TAG:
                raise ValueError('a screen needs previously admitted transition feedback')
            rules, valid = verify_screen(repair, previous, capability.allowed_commands, floor, anchor,
                                         f'{seed}:{index}', cap)
            if repair['charge'] != sum(row[3] for row in repair['resets']) or (
                    rules is not None and rules != attempt['rules']):
                raise ValueError('a repaired controller must match a metered candidate')
            if not valid and (audit['status'] != 'mode_mismatch' or attempt['rules'] is not None):
                raise ValueError('a failed repair screen cannot authorize admission')
        if attempt['approved']:
            previous = attempt['rules']
            ordinary = [value for mode, value, _, _ in audit['entry_evidence'] if mode == capability.catalogue.ordinary]
            anchor = max(archive.MIN_GAIN, archive.RETAINED_GAIN * (mean(ordinary) - floor))
