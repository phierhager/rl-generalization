"""Fit a second producing command from the evidence acquired by the first."""

from collections import Counter, defaultdict
from hashlib import sha256
from itertools import product
from random import Random
from unittest.mock import patch

import numpy as np

from wide_transfer import acquired_readout_roles as readout
from wide_transfer import recurrent_randomized_service as service
from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.exploration_gate_development import permits_exploration
from wide_transfer.persistent_event_feedback import readings
from wide_transfer.recurrent_feedback_expansion import UnverifiedReset
from wide_transfer.recurrent_option_learning import pressures
from wide_transfer.reset_receipt_development import authenticated_reset
from wide_transfer.transport_learner import CheckedTrials


TAG = 'adaptive_readout_producer'
ALTERNATE_RESETS = 4
BASE_CONTROL = readout.control


class ProducerPolicy:
    """Remember two readouts and select the later intervention only after the first arrives."""

    guards, table = {}, {}

    def __init__(self, reference, earlier, later, passive, cues, query, decide, *, evidence):
        self.reference, self.fallback = reference, reference.fallback
        self.representation = self
        self.earlier, self.later = earlier, later
        self.alternatives = {role.command: role for role in later}
        self.passive, self.cues = passive, frozenset(cues)
        self.query, self.decide, self.evidence = query, decide, evidence
        self.queries, self.visits = [], []

    def public(self, observation):
        return observation[0] if self.evidence else observation

    def start(self, observation):
        token = self.public(observation)
        return self.reference.representation.start(token), token, (None, None), (None, None), None

    def advance(self, context, action, observation):
        base, previous, values, delays, producer = context
        token = self.public(observation)
        memory = list(values)
        ages = [age+1 if age is not None else None for age in delays]
        if previous == self.earlier.cue:
            memory = [None, None]
            ages = [1 if action == self.earlier.command else None, None]
            producer = None
        elif previous == self.later[0].cue:
            producer = action if action in self.alternatives else None
            memory[1] = None
            ages[1] = 1 if producer is not None else None
        active = self.earlier, self.alternatives.get(producer)
        possible = [i for i, (role, age) in enumerate(zip(active, ages, strict=True))
                    if role is not None and age in role.delays and token not in self.passive]
        if len(possible) == 1:
            memory[possible[0]] = token
        original = self.reference.representation.advance(base, action, token)
        return original, token, tuple(memory), tuple(ages), producer

    def action(self, context, remaining, abort=False):
        if abort:
            return self.fallback
        original, cue, values, _, producer = context
        if cue == self.earlier.cue:
            return self.earlier.command
        if cue == self.later[0].cue and values[0] is not None:
            command = self.query(values[0])
            if command in self.alternatives:
                if self.evidence:
                    self.queries.append((values[0], command))
                return command
        elif cue in self.cues and producer is not None and None not in values:
            key = cue, values[0], producer, values[1]
            command = self.decide(key)
            if command is not None:
                if self.evidence:
                    self.visits.append((key, command))
                return command
        return self.reference.action(original, remaining)


def encode_role(role):
    return role.cue, role.command, role.delays, role.tokens


def control(reference, horizon, rules, *, evidence=False):
    if not rules or rules[0][0][0] != TAG:
        return BASE_CONTROL(reference, horizon, rules, evidence=evidence)
    (_, source, alternatives, passive, selectors), empty = rules[0]
    earlier = readout.Role(*source)
    later = tuple(readout.Role(*code) for code in alternatives)
    if (empty or len(later) != 2 or later[0].cue != later[1].cue or earlier.cue == later[0].cue
            or later[0].command == later[1].command):
        raise ValueError('adaptive acquisition requires two alternatives for the later producing cue')
    queries, decisions = dict(selectors), {}
    if not set(queries.values()).issubset({role.command for role in later}):
        raise ValueError('every proposed acquisition command needs a checked producer')
    for key, commands in rules[1:]:
        context = tuple(key)
        if len(context) != 4 or context in decisions or len(commands) != 1:
            raise ValueError('each supported commitment history must have one command')
        decisions[context] = commands[0]
    return DeadlineController(ProducerPolicy(reference, earlier, later, frozenset(passive),
                                             (key[0] for key in decisions), queries.get, decisions.get, evidence=evidence))


def discover_alternatives(sample, reference, actions, limit, spent, charge):
    reference_paths, survey = [], defaultdict(list)

    def observe(actor):
        trial, raw, safe = sample(actor)
        path = readings(trial)
        if actor.roles:
            role, = actor.roles
            found = readout.measurements(path, role.cue, actor.passive) if safe else set()
            survey[role.cue, role.command].append(found)
        else:
            reference_paths.append(path)
        return trial, raw, safe

    roles, cues, passive = readout.discover(observe, reference, actions, limit, spent, charge)
    if len(roles) != 2:
        return roles, cues, passive, ()
    first, second = roles
    order = {path.index(first.cue) < path.index(second.cue) for path in reference_paths
             if first.cue in path and second.cue in path}
    if len(order) != 1:
        return roles, cues, passive, ()
    earlier, later = (first, second) if True in order else (second, first)
    for command in actions:
        samples = survey[later.cue, command]
        if command == later.command or len(samples) != readout.SURVEY_RESETS or not all(samples):
            continue
        found = set().union(*samples)
        tokens = {token for _, token in found}
        if tokens.intersection(later.tokens) and tokens.isdisjoint(earlier.tokens):
            alternative = readout.Role(later.cue, command, tuple(sorted({lag for lag, _ in found})), tuple(sorted(tokens)))
            return (earlier, later), cues, passive, (later, alternative)
    return roles, cues, passive, ()


def estimate(records, alternatives, commands, adaptive):
    """Compare complete, supported downstream responses under each visited producer command."""
    contexts = tuple(sorted({context for _, _, visits in records for context, _ in visits}))
    if not contexts:
        return {}, {}, '', 0
    columns = tuple(product(contexts, commands))
    design = np.array([[visits[key] for key in columns] for _, _, visits in records], dtype=float)
    rewards = np.array([raw for raw, _, _ in records])
    queries = sum((query for _, query, _ in records), Counter())
    support = sum((visits for _, _, visits in records), Counter())
    signature = sha256(repr(columns).encode()+design.tobytes()+rewards.tobytes()+repr(sorted(queries.items())).encode()).hexdigest()
    allocated = design.reshape(len(records), len(contexts), len(commands))
    centered = (allocated-allocated.mean(axis=2, keepdims=True)).reshape(design.shape)
    centered -= centered.mean(axis=0)
    weights = np.linalg.solve(centered.T@centered+.5*np.eye(len(columns)), centered.T@(rewards-rewards.mean()))
    best, terms = {}, defaultdict(list)
    visitation = allocated.sum(axis=(0, 2))
    for key, count, contrasts in zip(contexts, visitation, weights.reshape(len(contexts), len(commands)), strict=True):
        eligible = [index for index, command in enumerate(commands) if support[key, command]]
        chosen = max(eligible, key=lambda index: contrasts[index])
        best[key] = commands[chosen]
        terms[key[:3]].append(count*contrasts)
    credited, exposed = Counter(), Counter()
    for (_, first, producer), contrasts in terms.items():
        values = np.stack(contrasts)
        credited[first, producer] += values.max(axis=1).sum()-values.sum(axis=0).max()
    producers = tuple(role.command for role in alternatives)
    usable = sorted({first for first, _ in queries if all(queries[first, producer] for producer in producers)})
    for first in usable:
        for producer in producers:
            exposed[producer] += queries[first, producer]
    if not usable:
        return {}, {}, signature, queries.total()
    constant = max(producers, key=lambda producer: sum(credited[key, producer] for key in usable)/exposed[producer])
    options = {key: max(producers, key=lambda producer: credited[key, producer]/queries[key, producer]) if adaptive else constant
               for key in usable}
    used = {key: command for key, command in best.items() if options.get(key[1]) == key[2]}
    return options, used, signature, queries.total()


def fit(sample, reference, earlier, alternatives, cues, passive, commands, seed, adaptive):
    rng = Random(f'adaptive-readout-assignments:{seed}')
    options = tuple(role.command for role in alternatives)
    records = []
    for _ in range(readout.FIT_RESETS):
        actor = ProducerPolicy(reference, earlier, alternatives, passive, cues, lambda _: rng.choice(options),
                               lambda _: rng.choice(commands), evidence=True)
        _, raw, safe = sample(actor)
        if not safe:
            return {}, {}, '', 0, len(records)+1, 1
        records.append((raw, Counter(actor.queries), Counter(actor.visits)))
    queries, decisions, signature, reached = estimate(records, alternatives, commands, adaptive)
    return queries, decisions, signature, reached, len(records), 0


def build(world, reference, capability, deadline, seed, floor, score, *, adaptive):
    if capability is None or not permits_exploration(world.interface, floor):
        raise ValueError('adaptive acquisition requires authenticated protected exploration')
    start = world.spent
    reader = CheckedTrials(EvidenceEpisodes(world, world.read_before_action))
    charge = reader.interface.horizon+1
    commands = tuple(command for command in capability.allowed_commands if command != reference.fallback)
    review = service.SELECTION_RESETS+(len(pressures(capability))-1)*service.PRESSURE_RESETS
    reserve = (readout.MAX_ROLES+1)*readout.ABLATION_RESETS+ALTERNATE_RESETS+readout.FIT_RESETS+review
    limit = deadline-reserve*charge
    receipt = dict(start=start, global_charge=0, fit_charge=0, scope_charge=0, readout_roles=(), readout_cues=(),
                   readout_ordinary=(), readout_omitted=(), readout_validated=False, readout_fit_resets=0,
                   readout_fit_losses=0, readout_fit_sha256='', readout_contexts=0, readout_unseen_visits=0,
                   readout_discovery_charge=0,
                   alternate_producers=(), alternate_confirmed=0, fit_query_visits=0,
                   fitted_query_states=0, selected_query_actions=0)

    def settle(policy=(), status='complete'):
        if world.spent > deadline:
            raise ValueError('producer fitting exceeded the protected interaction budget')
        receipt['fit_charge'] = world.spent-start-receipt['global_charge']-receipt['scope_charge']
        return policy, status, receipt

    if not commands or world.spent+readout.REFERENCE_RESETS*charge > limit:
        return settle()

    def sample(actor):
        trial, raw, _, verified = authenticated_reset(world, reader, DeadlineController(actor),
                                                      capability.catalogue.ordinary, floor, score)
        if not verified:
            raise UnverifiedReset
        return trial, raw, raw >= floor

    try:
        roles, cues, passive, alternatives = discover_alternatives(sample, reference, commands, limit,
                                                                  lambda: world.spent, charge)
        receipt['global_charge'] = world.spent-start
        codes = tuple(map(encode_role, roles))
        receipt.update(readout_roles=codes, readout_cues=cues, readout_discovery_charge=receipt['global_charge'])
        if not roles:
            return settle()
        valid, active, omitted = readout.validate_producers(sample, reference, roles, passive, seed)
        receipt.update(readout_ordinary=active, readout_omitted=omitted, readout_validated=valid)
        if not valid:
            return settle()
        use_joint = False
        if alternatives:
            extra = alternatives[1]
            confirmed = 0
            for _ in range(ALTERNATE_RESETS):
                actor = readout.ReadoutPolicy(reference, (roles[0], extra), passive, None, evidence=True)
                trial, _, safe = sample(actor)
                confirmed += safe and any(lag in extra.delays and token in extra.tokens
                                          for lag, token in readout.measurements(readings(trial), extra.cue, passive))
            receipt.update(alternate_producers=tuple(map(encode_role, alternatives)), alternate_confirmed=confirmed)
            use_joint = confirmed >= ALTERNATE_RESETS-1
        if use_joint:
            selectors, decisions, digest, visits, count, losses = fit(sample, reference, roles[0], alternatives,
                                                                    cues, passive, commands, seed, adaptive)
            header = TAG, encode_role(roles[0]), tuple(map(encode_role, alternatives)), tuple(sorted(passive)), tuple(sorted(selectors.items()))
            receipt.update(fit_query_visits=visits, fitted_query_states=len(selectors),
                           selected_query_actions=len(set(selectors.values())))
        else:
            decisions, count, losses, digest, unseen = readout.fit(sample, reference, roles, passive, cues, commands, seed, True)
            header = readout.TAG, True, codes, tuple(sorted(passive))
            receipt['readout_unseen_visits'] = unseen
        receipt.update(readout_fit_resets=count, readout_fit_losses=losses, readout_fit_sha256=digest, readout_contexts=len(decisions))
        if not decisions:
            return settle()
        rules = ((header, ()), *((key, (command,)) for key, command in sorted(decisions.items())))
        with patch.object(service, 'control', control):
            gain, _ = service.shortlist(world, reader, reference, capability, rules, (), floor, score, seed)
            if gain is None:
                return settle()
            before = world.spent
            protected = service.screen(world, reader, reference, capability, rules, floor, score, seed)
            receipt['scope_charge'] = world.spent-before
        return settle(((gain, header[0], rules),) if protected else ())
    except UnverifiedReset:
        return settle(status='mode_mismatch')
