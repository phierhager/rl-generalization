"""Discover recurring readout cues and fit commitments using accumulated evidence."""

from collections import Counter
from hashlib import sha256
from itertools import product
from random import Random
from unittest.mock import patch

import numpy as np

from wide_transfer import acquired_readout_roles as readout
from wide_transfer import adaptive_readout_producer as adaptive
from wide_transfer import readout_role_repair as repair
from wide_transfer import recurrent_randomized_service as service
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.persistent_event_feedback import readings


TAG = 'repeated_readout_feedback'
BASE_CONTROL, BASE_FIT = adaptive.control, readout.fit
BASE_REVALIDATE, BASE_ARCHIVE = repair.revalidate, repair.archived_roles
SHORTLIST, SCREEN = service.shortlist, service.screen


def cue_candidates(paths):
    visits = Counter(token for path in paths for token in path)
    resets = Counter(token for path in paths for token in set(path))
    isolated = Counter(token for path in paths for index, token in enumerate(path)
                       if (index == 0 or path[index-1] != token) and (index+1 == len(path) or path[index+1] != token))
    ranked = sorted((token for token in resets if resets[token] >= 4), key=lambda token: (-resets[token], token))
    low = [token for token in ranked if visits[token] < .2*visits.total()]
    recurring = [token for token in ranked if token not in low and isolated[token] >= .75*visits[token]]
    return tuple((*low, *recurring)[:readout.MAX_CUES]), tuple(recurring)


def separator(paths, roles):
    if len(roles) != 2:
        return None
    supported = []
    for anchor, later in (roles, roles[::-1]):
        repeated = 0
        for path in paths:
            starts = [index for index, token in enumerate(path) if token == anchor.cue]
            intervals = [path[start+1:end].count(later.cue) for start, end in zip(starts, starts[1:])]
            repeated += len(intervals) >= 2 and min(intervals) >= 2
        if repeated >= 4:
            supported.append((anchor.cue, later.cue))
    return supported[0] if len(supported) == 1 else None


def survey_commands(cues, recurring, actions, episodes):
    if not set(cues).intersection(recurring):
        return list(product(cues, actions))
    observed = {cue: set() for cue in cues}
    for episode in episodes:
        for cue, (_, command, _) in zip(readings(episode), episode.trace, strict=True):
            if cue in observed:
                observed[cue].add(command)
    deviations = {cue: tuple(command for command in actions if observed[cue] != {command}) for cue in cues}
    # Cover the admitted cues before spending another reset block on one cue.
    return [(cue, deviations[cue][index]) for index in range(len(actions)) for cue in cues if index < len(deviations[cue])]


class RepeatedReadouts(readout.ReadoutPolicy):
    def __init__(self, reference, roles, passive, choose, cues, scope, *, aggregate, evidence):
        super().__init__(reference, roles, passive, choose, cues, timing=True, evidence=evidence)
        self.anchor, cue = scope
        self.repeated_index = next(index for index, role in enumerate(roles) if role.cue == cue)
        self.aggregate = aggregate
        self.paired_visits = []

    def start(self, observation):
        return super().start(observation), ()

    def advance(self, state, action, observation):
        current, votes = state
        updated = super().advance(current, action, observation)
        _, observed, _, ages = updated
        matched = [index for index, (age, role) in enumerate(zip(ages, self.roles, strict=True))
                   if age in role.delays and observed not in self.passive]
        if current[1] == self.anchor:
            votes = ()
        if matched == [self.repeated_index]:
            votes = (*votes, observed)
        return updated, votes

    def action(self, state, remaining, abort=False):
        latest, votes = state
        original, cue, retained, ages = latest
        grouped = retained
        if votes:
            counts = Counter(votes)
            winner = max(counts, key=lambda value: (counts[value], value == votes[-1]))
            index = self.repeated_index
            grouped = (*retained[:index], winner, *retained[index+1:])
        context = (original, cue, grouped, ages) if self.aggregate else latest
        before = len(self.visits)
        command = super().action(context, remaining, abort)
        if len(self.visits) != before:
            self.paired_visits.append(((cue, *retained), (cue, *grouped), command, len(votes)))
        return command


def archived_roles(rules):
    header = rules[0][0]
    if header[0] == TAG:
        _, _, codes, _ = header
        return (tuple(readout.Role(*role) for role in codes),)
    return BASE_ARCHIVE(rules)


def control(reference, horizon, rules, *, evidence=False):
    if not rules or rules[0][0][0] != TAG:
        return BASE_CONTROL(reference, horizon, rules, evidence=evidence)
    (_, scope, _, passive), empty = rules[0]
    roles, = archived_roles(rules)
    decisions = {tuple(key): actions[0] for key, actions in rules[1:]}
    if (empty or len(roles) != 2 or len(decisions) != len(rules)-1
            or set(scope) != {role.cue for role in roles}):
        raise ValueError('an accumulated readout policy requires two checked roles and unique decision contexts')
    return DeadlineController(RepeatedReadouts(reference, roles, frozenset(passive), decisions.get,
                                               (key[0] for key in decisions), scope, aggregate=True, evidence=evidence))


def estimate(examples, aggregate):
    records = [Counter((grouped if aggregate else recent, command) for recent, grouped, command, _ in visits)
               for _, visits in examples]
    columns = tuple(sorted(set().union(*records)))
    if not columns:
        return {}
    design = np.array([[visits[key] for key in columns] for visits in records], dtype=float)
    payoff = np.array([raw for raw, _ in examples])
    design -= design.mean(axis=0)
    coefficients = np.linalg.solve(design.T@design+.5*np.eye(len(columns)), design.T@(payoff-payoff.mean()))
    selected = {}
    for (key, command), value in zip(columns, coefficients, strict=True):
        if value > selected.get(key, (.002, None))[0]:
            selected[key] = value, command
    return {key: command for key, (_, command) in selected.items()}


class RepeatedEvidence:
    """Carry shared survey and fitting evidence through one protected proposal."""

    def __init__(self, aggregate):
        self.aggregate = aggregate
        self.paths = []
        self.scope = ()
        self.details = dict(repeated_cues=(), repeated_scope=(), repeated_fit_sha256='', repeated_decisions=0,
                            repeated_summary_changes=0, repeated_fit_resets=0)
        self.encoded_roles = ()

    def discover(self, sample, reference, actions, limit, spent, charge):
        episodes = [sample(readout.ReadoutPolicy(reference, (), (), None, evidence=True))[0]
                    for _ in range(readout.REFERENCE_RESETS)]
        self.paths = [readings(episode) for episode in episodes]
        cues, recurring = cue_candidates(self.paths)
        self.details['repeated_cues'] = recurring
        passive = frozenset(token for path in self.paths for token in path)
        candidates = []
        for cue, command in survey_commands(cues, recurring, actions, episodes):
            if spent()+readout.SURVEY_RESETS*charge > limit:
                break
            actor = readout.ReadoutPolicy(reference, (readout.Role(cue, command, (), ()),), passive, None, evidence=True)
            samples = []
            for _ in range(readout.SURVEY_RESETS):
                episode, _, safe = sample(actor)
                samples.append(readout.measurements(readings(episode), cue, passive) if safe else set())
            if all(samples):
                seen = set().union(*samples)
                candidates.append(readout.Role(cue, command, tuple(sorted({lag for lag, _ in seen})),
                                               tuple(sorted({token for _, token in seen}))))
        roles, used_cues, used_tokens = [], set(), set()
        for role in sorted(candidates, key=lambda item: (-len(item.tokens), item.cue, item.command)):
            if role.cue not in used_cues and used_tokens.isdisjoint(role.tokens):
                roles.append(role)
                used_cues.add(role.cue)
                used_tokens.update(role.tokens)
                if len(roles) == readout.MAX_ROLES:
                    break
        return tuple(roles), cues, passive

    def revalidate(self, sample, reference, programs, seed):
        self.paths = []

        def observe(actor):
            row = sample(actor)
            if not actor.roles:
                self.paths.append(readings(row[0]))
            return row

        return BASE_REVALIDATE(observe, reference, programs, seed)

    def fit(self, sample, reference, roles, passive, cues, commands, seed, timing):
        self.scope = ()
        self.encoded_roles = ()
        scope = separator(self.paths, roles)
        if scope is None or not timing:
            return BASE_FIT(sample, reference, roles, passive, cues, commands, seed, timing)
        chooser = Random(f'readout-commitment-assignments:{seed}')
        examples = []
        for _ in range(readout.FIT_RESETS):
            actor = RepeatedReadouts(reference, roles, passive, lambda _: chooser.choice(commands), cues, scope,
                                     aggregate=False, evidence=True)
            _, raw, safe = sample(actor)
            if not safe:
                return {}, len(examples)+1, 1, '', 0
            examples.append((raw, tuple(actor.paired_visits)))
        repeated = sum(count >= 2 for _, visits in examples for _, _, _, count in visits)
        changed = sum(recent != summary for _, visits in examples for recent, summary, _, _ in visits)
        use_majority = self.aggregate and repeated > 0
        decisions = estimate(examples, use_majority)
        signature = sha256(repr(examples).encode()).hexdigest()
        self.details.update(repeated_scope=scope, repeated_fit_sha256=signature, repeated_decisions=repeated,
                            repeated_summary_changes=changed, repeated_fit_resets=len(examples))
        if use_majority and decisions:
            self.scope = scope
            self.encoded_roles = tuple(map(adaptive.encode_role, roles))
        out_of_survey = sum(any(token not in role.tokens for token, role in zip(recent[1:], roles, strict=True))
                            for _, visits in examples for recent, _, _, _ in visits)
        return decisions, len(examples), 0, signature, out_of_survey

    def rules(self, rules):
        if not self.scope or not rules or rules[0][0][0] != readout.TAG:
            return rules
        (_, _, codes, passive), empty = rules[0]
        if codes != self.encoded_roles:
            return rules
        return (((TAG, self.scope, codes, passive), empty), *rules[1:])

    def shortlist(self, world, reader, reference, capability, proposed, baseline, floor, score, seed):
        return SHORTLIST(world, reader, reference, capability, self.rules(proposed), baseline, floor, score, seed)

    def screen(self, world, reader, reference, capability, rules, floor, score, seed):
        return SCREEN(world, reader, reference, capability, self.rules(rules), floor, score, seed)


def build(portfolio, world, reference, capability, deadline, seed, floor, score, *, aggregate):
    variant = RepeatedEvidence(aggregate)
    with (patch.multiple(readout, discover=variant.discover, fit=variant.fit),
          patch.multiple(repair, revalidate=variant.revalidate, archived_roles=archived_roles),
          patch.multiple(service, shortlist=variant.shortlist, screen=variant.screen),
          patch.object(adaptive, 'control', control)):
        candidates, status, receipt = repair.build(portfolio, world, reference, capability, deadline, seed, floor, score, flexible=True)
    options = tuple((gain, label if transformed is rules else TAG, transformed) for gain, label, rules in candidates
                    for transformed in (variant.rules(rules),))
    return options, status, dict(receipt, **variant.details)
