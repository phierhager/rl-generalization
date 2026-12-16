"""Repair a checked report controller by reopening its decision bindings."""

from collections import Counter
from contextlib import nullcontext
from itertools import combinations, product
from random import Random
from statistics import mean
from unittest.mock import patch

from wide_transfer import acquired_readout_roles as readout
from wide_transfer import adaptive_readout_producer as producer
from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.reset_receipt_development import authenticated_reset
from wide_transfer.transport_learner import CheckedTrials


COLD, REFIT, REBIND = 'fresh_report_discovery', 'checked_roles', 'checked_bindings'
ROLES_REPEATS, FIT_RESETS, CHECK_RESETS, MAX_BANK = 3, 24, 4, 16
RETAINED_GAIN = .80


def revalidate(sample, reference, previous, seed):
    (_, first, later, passive, _), _ = previous[0]
    earlier = readout.Role(*first)
    alternatives = tuple(readout.Role(*role) for role in later)
    roles = earlier, *alternatives
    vocabulary = set(passive).union(*(role.tokens for role in roles))
    treatments = (), (earlier,), *((earlier, other) for other in alternatives)
    assignments = list(range(len(treatments)))*ROLES_REPEATS
    Random(f'{seed}:producer-role-revalidation').shuffle(assignments)
    active, omitted = Counter(), Counter()
    response = {role: set() for role in roles}
    for index in assignments:
        producing = treatments[index]
        path, _, valid = sample(readout.ReadoutPolicy(reference, producing, passive, None, evidence=True))
        if not valid:
            return None, 'invalid_receipt'
        if set(path) - vocabulary:
            return None, 'changed_vocabulary'
        for role in roles:
            competing = role in alternatives and role not in producing and any(
                alternative in producing for alternative in alternatives)
            if competing:
                continue
            evidence = readout.measurements(path, role.cue, vocabulary.difference(role.tokens))
            if role in producing:
                active[role] += bool(evidence)
                response[role].update(evidence)
            else:
                omitted[role] += bool(evidence)
    for role, measurements in response.items():
        required = 3*ROLES_REPEATS if role == earlier else ROLES_REPEATS
        if (active[role] < required - 1 or omitted[role]
                or {token for _, token in measurements} != set(role.tokens)):
            return None, 'unverified_role'
    updated = tuple(readout.Role(role.cue, role.command, tuple(sorted({lag for lag, _ in response[role]})), role.tokens)
                    for role in roles)
    commitment_cues = tuple(sorted({key[0] for key, _ in previous[1:]}))
    return (updated[0], updated[1:], passive, commitment_cues), 'retained'


def refit(sample, reference, archive, seed, commands):
    earlier, later, passive, commitment_cues = archive
    rng = Random(f'{seed}:producer-rebinding')
    options = tuple(role.command for role in later)
    rows = []
    for _ in range(FIT_RESETS):
        policy = producer.ProducerPolicy(reference, earlier, later, passive, commitment_cues,
                                        lambda _: rng.choice(options), lambda _: rng.choice(commands), evidence=True)
        _, raw, valid = sample(policy)
        if not valid:
            return ()
        rows.append((raw, Counter(policy.queries), Counter(policy.visits)))
    selectors, decisions, _, _ = producer.estimate(rows, later, commands, True)
    if set(selectors) != set(earlier.tokens) or not decisions:
        return ()
    encode = producer.encode_role
    header = producer.TAG, encode(earlier), tuple(map(encode, later)), tuple(passive), tuple(sorted(selectors.items()))
    return ((header, ()), *((key, (command,)) for key, command in sorted(decisions.items())))


def transpositions(labels):
    return ({}, *({first: second, second: first} for first, second in combinations(sorted(set(labels)), 2)))


def candidates(model, previous):
    earlier, later, passive, _ = model
    (_, _, _, _, queries), _ = previous[0]
    shared = set(later[0].tokens).intersection(later[1].tokens)
    options = transpositions(earlier.tokens), transpositions(role.command for role in later), transpositions(shared)
    encode = producer.encode_role
    bank = {}
    for first_map, query_map, report_map in product(*options):
        selectors = tuple(sorted((first_map.get(token, token), query_map.get(command, command))
                                 for token, command in queries))
        decisions = []
        for (cue, token, command, report), action in previous[1:]:
            key = cue, first_map.get(token, token), query_map.get(command, command), report_map.get(report, report)
            decisions.append((key, action))
        header = producer.TAG, encode(earlier), tuple(map(encode, later)), tuple(passive), selectors
        bank.setdefault(((header, ()), *sorted(decisions)), None)
        if len(bank) > MAX_BANK:
            return ()
    return tuple(bank)


def search(sample, restore, bank, seed):
    if not bank:
        return ()
    rng = Random(f'{seed}:response-bindings')
    records = [[] for _ in bank]
    replicated = max(1, FIT_RESETS//(2*len(bank)))
    order = list(range(len(bank)))*replicated
    rng.shuffle(order)
    for index in order:
        _, raw, valid = sample(restore(bank[index]))
        if not valid:
            return ()
        records[index].append(raw)
    finalists = sorted(range(len(bank)), key=lambda index: (-mean(records[index]), index))[:2]
    fresh = {index: [] for index in finalists}
    order = [finalists[index%len(finalists)] for index in range(FIT_RESETS-len(order))]
    rng.shuffle(order)
    for index in order:
        _, raw, valid = sample(restore(bank[index]))
        if not valid:
            return ()
        fresh[index].append(raw)
    return bank[max(finalists, key=lambda index: (mean(fresh[index]), -index))]


class Repair:
    def __init__(self, mode):
        self.mode, self.previous, self.anchor = mode, None, None

    def admitted(self, proposal, audit, ordinary, floor):
        rules = proposal[2]
        if rules[0][0][0] != producer.TAG:
            self.previous, self.anchor = None, None
            return
        self.previous = rules
        self.anchor = mean(raw for mode, raw, _, _ in audit['entry_evidence'] if mode == ordinary)-floor

    def fit(self, world, reference, capability, deadline, seed, floor, score):
        start, span = world.spent, world.interface.horizon+1
        ordinary = capability.catalogue.ordinary
        reader = CheckedTrials(EvidenceEpisodes(world, world.read_before_action))
        context = patch.object(world, 'discovery_scope', True) if hasattr(world, 'discovery_scope') else nullcontext()
        receipts = []
        proof = dict(revalidation='no_archive', reused=False, bank=0, cold_status=None)

        def record(world, checked, actor, mode, floor, score):
            result = authenticated_reset(world, checked, actor, mode, floor, score)
            _, raw, charge, valid = result
            receipts.append((mode, raw, charge, valid))
            return result

        def sample(actor):
            rollout, raw, _, valid = record(world, reader, actor, ordinary, floor, score)
            return readout.readings(rollout), raw, valid and raw >= floor

        def observe(actor):
            return sample(DeadlineController(actor))

        def restore(rules):
            return producer.control(reference, world.interface.horizon, rules, evidence=True)

        def valid():
            return all(raw >= floor and authenticated for _, raw, _, authenticated in receipts)

        options, status = (), 'complete'
        can_reuse = (
            self.mode != COLD and self.previous is not None
            and start + span*(4*ROLES_REPEATS + FIT_RESETS + CHECK_RESETS) <= deadline
        )
        with context:
            if can_reuse:
                model, proof['revalidation'] = revalidate(observe, reference, self.previous, seed)
                proof['checks'] = tuple(receipts)
                if model is not None:
                    if self.mode == REFIT:
                        commands = tuple(sorted(set(capability.allowed_commands) - {reference.fallback}))
                        rules = refit(observe, reference, model, seed, commands)
                    else:
                        bank = candidates(model, self.previous)
                        proof['bank'] = len(bank)
                        rules = search(sample, restore, bank, seed)
                    holdout = []
                    for _ in range(CHECK_RESETS if rules else 0):
                        _, value, clean = sample(restore(rules))
                        holdout.append(value)
                        if not clean:
                            break
                    proof['retained_ratio'] = (mean(holdout)-floor)/self.anchor if holdout and self.anchor > 0 else None
                    if (valid() and len(holdout) == CHECK_RESETS
                            and proof['retained_ratio'] is not None and proof['retained_ratio'] >= RETAINED_GAIN):
                        options = ((0., producer.TAG, rules),)
                        proof['reused'] = True
            proof['searches'] = tuple(receipts[len(proof.get('checks', ())):])
            begin = len(receipts)
            if not options and valid():
                with (patch.object(producer, 'authenticated_reset', record),
                      patch.object(producer.service, 'authenticated_reset', record)):
                    options, status, cold = producer.build(world, reference, capability, deadline, seed, floor,
                                                           score, adaptive=True)
                proof['cold_status'] = status
                proof['cold_evidence'] = {key: cold[key] for key in ('readout_roles', 'readout_validated',
                    'alternate_confirmed', 'selected_query_actions', 'fit_query_visits')}
            proof['source'] = tuple(receipts[begin:])
        if not valid():
            options, status = (), 'mode_mismatch'
        cost = world.spent-start
        if cost != sum(charge for _, _, charge, _ in receipts) or receipts and world.spent > deadline:
            raise ValueError('every producer reset must charge its actual interactions')
        return options, status, dict(proof, start=start, fit_charge=cost,
                                     checks=proof.get('checks', ()), model=self.mode if can_reuse else COLD)
