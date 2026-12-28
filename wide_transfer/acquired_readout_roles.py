"""Learn to use protected observations identified by the commands that produce them."""

from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from itertools import product
from random import Random
from unittest.mock import patch

import numpy as np

from wide_transfer import observable_cycle_feedback as cycles
from wide_transfer import recurrent_randomized_service as service
from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.exploration_gate_development import permits_exploration
from wide_transfer.history_repair_study import tuples
from wide_transfer.persistent_event_feedback import readings
from wide_transfer.recurrent_option_learning import pressures
from wide_transfer.recurrent_feedback_expansion import UnverifiedReset
from wide_transfer.reset_receipt_development import authenticated_reset
from wide_transfer.transport_learner import CheckedTrials


TAG = 'acquired_readout_roles'
REFERENCE_RESETS, SURVEY_RESETS, ABLATION_RESETS, FIT_RESETS = 12, 4, 4, 64
MAX_CUES, MAX_LAG, MAX_ROLES = 6, 6, 2
BASE_CONTROL = cycles.BACKGROUND_CONTROL


@dataclass(frozen=True)
class Role:
    cue: int
    command: int
    delays: tuple
    tokens: tuple


class ReadoutPolicy:
    guards, table = {}, {}

    def __init__(self, reference, roles, passive, choose, cues=(), *, timing=False, evidence=False):
        self.reference, self.fallback = reference, reference.fallback
        self.representation = self
        self.roles, self.passive, self.choose, self.cues = roles, passive, choose, frozenset(cues)
        self.timing, self.evidence = timing, evidence
        self.producers = {role.cue: role.command for role in roles}
        self.visits = []

    def public(self, observation):
        return observation[0] if self.evidence else observation

    def start(self, observation):
        token = self.public(observation)
        empty = (None,)*len(self.roles)
        return self.reference.representation.start(token), token, empty, empty

    def advance(self, context, action, observation):
        original, previous, retained, delays = context
        token = self.public(observation)
        ages, values = [], []
        for role, age, value in zip(self.roles, delays, retained, strict=True):
            if previous == role.cue:
                ages.append(1 if action == role.command else None)
                values.append(None)
            else:
                ages.append(age+1 if age is not None else None)
                values.append(value)
        possible = [i for i, (role, age) in enumerate(zip(self.roles, ages, strict=True))
                    if age in role.delays and token not in self.passive and (self.timing or token in role.tokens)]
        if len(possible) == 1:
            values[possible[0]] = token
        base = self.reference.representation.advance(original, action, token)
        return base, token, tuple(values), tuple(ages)

    def action(self, context, remaining, abort=False):
        if abort:
            return self.fallback
        original, reading, memory, _ = context
        if reading in self.producers:
            return self.producers[reading]
        if reading in self.cues and all(value is not None for value in memory):
            key = (reading, *memory)
            selected = self.choose(key)
            if selected is not None:
                if self.evidence:
                    self.visits.append((key, selected))
                return selected
        return self.reference.action(original, remaining)


def control(reference, horizon, rules, *, evidence=False):
    if not rules or rules[0][0][0] != TAG:
        return BASE_CONTROL(reference, horizon, rules, evidence=evidence)
    (_, timing, codes, passive), empty = rules[0]
    roles = tuple(Role(*code) for code in codes)
    choices = {}
    if empty or not 1 <= len(roles) <= MAX_ROLES or len({role.cue for role in roles}) != len(roles):
        raise ValueError('a readout controller needs distinct producing cues')
    for key, actions in rules[1:]:
        if len(key) != len(roles)+1 or len(actions) != 1 or tuple(key) in choices:
            raise ValueError('each readout context needs exactly one assigned command')
        choices[tuple(key)] = actions[0]
    actor = ReadoutPolicy(reference, roles, frozenset(passive), choices.get,
                          (context[0] for context in choices), timing=timing, evidence=evidence)
    return DeadlineController(actor)


def measurements(path, cue, passive):
    """Readouts absent from passive data, at measured lags after the most recent cue."""
    returns, seen = set(), None
    for age, token in enumerate(path):
        if token == cue:
            seen = age
        elif seen is not None and age-seen <= MAX_LAG and token not in passive:
            returns.add((age-seen, token))
    return returns


def discover(sample, reference, actions, source_limit, spent, charge):
    passive_paths = [readings(sample(ReadoutPolicy(reference, (), (), None, evidence=True))[0])
                     for _ in range(REFERENCE_RESETS)]
    reset_counts = Counter(token for path in passive_paths for token in set(path))
    time_counts = Counter(token for path in passive_paths for token in path)
    total = time_counts.total()
    cue_order = sorted((token for token in reset_counts if reset_counts[token] >= 4 and time_counts[token] < .2*total),
                       key=lambda token: (-reset_counts[token], token))
    cues, passive = tuple(cue_order[:MAX_CUES]), frozenset(time_counts)
    candidates = []
    for cue, command in product(cues, actions):
        if spent() + SURVEY_RESETS*charge > source_limit:
            break
        producer = Role(cue, command, (), ())
        evidence = []
        for _ in range(SURVEY_RESETS):
            trial, _, safe = sample(ReadoutPolicy(reference, (producer,), passive, None, evidence=True))
            evidence.append(measurements(readings(trial), cue, passive) if safe else set())
        if all(evidence):
            observations = set().union(*evidence)
            delays = tuple(sorted({delay for delay, _ in observations}))
            tokens = tuple(sorted({token for _, token in observations}))
            candidates.append(Role(cue, command, delays, tokens))

    roles, assigned_cues, assigned_tokens = [], set(), set()
    for role in sorted(candidates, key=lambda item: (-len(item.tokens), item.cue, item.command)):
        if role.cue not in assigned_cues and assigned_tokens.isdisjoint(role.tokens):
            roles.append(role)
            assigned_cues.add(role.cue)
            assigned_tokens.update(role.tokens)
            if len(roles) == MAX_ROLES:
                break
    return tuple(roles), cues, passive


def validate_producers(sample, reference, roles, passive, seed):
    """Omit each proposed producer in independently assigned protected comparisons."""
    order = list((*range(len(roles)), None)*ABLATION_RESETS)
    Random(f'producer-omission:{seed}').shuffle(order)
    exposed, omitted = Counter(), Counter()
    for absent in order:
        active = tuple(role for index, role in enumerate(roles) if index != absent)
        trial, _, safe = sample(ReadoutPolicy(reference, active, passive, None, evidence=True))
        if not safe:
            return False, (), ()
        path = readings(trial)
        for index, role in enumerate(roles):
            found = any(delay in role.delays for delay, _ in measurements(path, role.cue, passive))
            if index == absent:
                omitted[index] += found
            elif absent is None:
                exposed[index] += found
    active_counts, omitted_counts = [tuple(counter[index] for index in range(len(roles))) for counter in (exposed, omitted)]
    passed = min(active_counts, default=0) >= ABLATION_RESETS-1 and not any(omitted_counts)
    return passed, active_counts, omitted_counts


def fit(sample, reference, roles, passive, cues, actions, seed, timing):
    rng = Random(f'readout-commitment-assignments:{seed}')
    trials = []
    for _ in range(FIT_RESETS):
        actor = ReadoutPolicy(reference, roles, passive, lambda _: rng.choice(actions), cues,
                              timing=True, evidence=True)
        _, raw, safe = sample(actor)
        if not safe:
            return {}, len(trials)+1, 1, '', 0
        trials.append((raw, Counter(actor.visits)))
    columns = tuple(sorted({key for _, visits in trials for key in visits}))
    if not columns:
        return {}, FIT_RESETS, 0, '', 0
    design = np.array([[visits[key] for key in columns] for _, visits in trials], dtype=float)
    earnings = np.array([raw for raw, _ in trials])
    signature = sha256(repr(columns).encode()+design.tobytes()+earnings.tobytes()).hexdigest()
    listed = [all(token in role.tokens for role, token in zip(roles, key[1:], strict=True)) for key, _ in columns]
    unseen_visits = int(design[:, np.logical_not(listed)].sum())
    if not timing:
        columns = tuple(key for key, keep in zip(columns, listed, strict=True) if keep)
        design = design[:, listed]
    centered = design-design.mean(axis=0)
    effects = np.linalg.solve(centered.T@centered+.5*np.eye(len(columns)), centered.T@(earnings-earnings.mean()))
    selected = {}
    for (key, action), score in zip(columns, effects, strict=True):
        if score > selected.get(key, (.002, None))[0]:
            selected[key] = (score, action)
    return {key: entry[1] for key, entry in selected.items()}, FIT_RESETS, 0, signature, unseen_visits


def build(world, reference, capability, deadline, seed, floor, score, *, timing):
    """Propose a scoped readout policy for the existing independent release audit."""
    if capability is None or not permits_exploration(world.interface, floor):
        raise ValueError('readout discovery requires authenticated protected exploration')
    start = world.spent
    reader = CheckedTrials(EvidenceEpisodes(world, world.read_before_action))
    charge = reader.interface.horizon+1
    actions = tuple(action for action in capability.allowed_commands if action != reference.fallback)
    review = 2*service.SELECTION_RESETS+(len(pressures(capability))-1)*service.PRESSURE_RESETS
    validate = (MAX_ROLES+1)*ABLATION_RESETS
    discovery_limit = deadline-(validate+FIT_RESETS+review)*charge
    receipt = dict(start=start, global_charge=0, fit_charge=0, scope_charge=0, readout_roles=(), readout_cues=(),
                   readout_ordinary=(), readout_omitted=(), readout_validated=False, readout_fit_resets=0,
                   readout_fit_losses=0, readout_fit_sha256='', readout_contexts=0, readout_unseen_visits=0)
    if not actions or world.spent+REFERENCE_RESETS*charge > discovery_limit:
        return (), 'complete', receipt

    def sample(actor):
        trial, raw, _, verified = authenticated_reset(world, reader, DeadlineController(actor),
                                                      capability.catalogue.ordinary, floor, score)
        if not verified:
            raise UnverifiedReset
        return trial, raw, raw >= floor

    def finish(options=(), status='complete'):
        if world.spent > deadline:
            raise ValueError('readout discovery exceeded its protected interaction budget')
        receipt['fit_charge'] = world.spent-start-receipt['global_charge']-receipt['scope_charge']
        return options, status, receipt

    try:
        roles, cues, passive = discover(sample, reference, actions, discovery_limit, lambda: world.spent, charge)
        receipt['global_charge'] = world.spent-start
        codes = tuple((role.cue, role.command, role.delays, role.tokens) for role in roles)
        receipt.update(readout_roles=codes, readout_cues=cues)
        if not roles:
            return finish()
        valid, active, omitted = validate_producers(sample, reference, roles, passive, seed)
        receipt.update(readout_ordinary=active, readout_omitted=omitted, readout_validated=valid)
        if not valid:
            return finish()
        choices, count, losses, signature, unseen = fit(sample, reference, roles, passive, cues, actions, seed, timing)
        receipt.update(readout_fit_resets=count, readout_fit_losses=losses, readout_fit_sha256=signature,
                       readout_contexts=len(choices), readout_unseen_visits=unseen)
        if not choices:
            return finish()
        rules = (((TAG, timing, codes, tuple(sorted(passive))), ()),
                 *((key, (command,)) for key, command in sorted(choices.items())))
        rules = tuples(rules)
        with patch.object(service, 'control', control):
            gain, _ = service.shortlist(world, reader, reference, capability, rules, (), floor, score, seed)
            if gain is None:
                return finish()
            before = world.spent
            safe = service.screen(world, reader, reference, capability, rules, floor, score, seed)
            receipt['scope_charge'] = world.spent-before
        return finish(((gain, TAG, rules),) if safe else ())
    except UnverifiedReset:
        return finish(status='mode_mismatch')
