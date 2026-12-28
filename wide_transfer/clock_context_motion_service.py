"""Offer verified context-guided motion through protected live policy service."""

from random import Random
from statistics import mean
from unittest.mock import patch

import numpy as np

from wide_transfer import checked_completion_service as previous
from wide_transfer import clock_context_motion as coded
from wide_transfer import evidence_selected_control as control
from wide_transfer.envelope_learner import DeadlineController


BASE_RUN, BASE_FIT, BASE_ADMITTED = previous.run, previous.fit, previous.admitted
BASE_RESTORE, BASE_LOCAL_RESTORE = previous.restore, previous.restore_local
PREVIEW, QUICK_REPEATS = 6, 4
RECHECK_ERROR, RETAINED_GAIN = .15, .80


def restore(reference, horizon, rules, *, evidence=False):
    if rules[0][0][0] == coded.TAG:
        return coded.restore(reference, horizon, rules, evidence=evidence)
    return BASE_RESTORE(reference, horizon, rules, evidence=evidence)


def restore_local(reference, horizon, rules, *, evidence=False):
    if rules[0][0][0] == coded.TAG:
        return coded.restore(reference, horizon, rules, evidence=evidence)
    return BASE_LOCAL_RESTORE(reference, horizon, rules, evidence=evidence)


def measurements(records):
    paths = []
    for trial, _ in records:
        words, actions = control.words_and_commands(trial, include_terminal=True)
        if any(type(word) is not int or word < 0 for word in words):
            return None
        paths.append((words[:-1], actions[:-1]))
    if not paths or len({len(words) for words, _ in paths}) != 1:
        return None
    return tuple(map(np.asarray, zip(*paths, strict=True)))


def forecast_matches(controller, words, commands):
    role = controller.role
    age = np.arange(words.shape[-1])
    if words.shape[-1] < 2 or not np.all((words - age) % role.period == role.offset):
        return False
    principal, subsidiary = np.divmod(words // role.period // role.contexts, controller.factor)
    primary = (principal - controller.means[0]) / controller.scales[0]
    secondary = (subsidiary - controller.means[1]) / controller.scales[1]
    state = coded.state_features(primary[..., :-1], secondary[..., :-1])
    indicators = (commands[..., None] == np.asarray(controller.commands)).astype(float)
    features = coded.action_features(state, indicators)
    error = np.square(primary[..., 1:] - features @ controller.weights).mean()
    return bool(error <= RECHECK_ERROR)


def examine(trials, reference, commands, seed):
    actor = DeadlineController(coded.motion.Burst(commands, f'{seed}:clock-role-recheck', reference.fallback))
    records = trials.gather(actor, PREVIEW, 'public_clock_role_preview')
    sample = measurements(records) if len(records) == PREVIEW else None
    return sample if sample and coded.roles(sample[0]) is not None else None


def refresh(trials, reference, seed, archive, observations):
    rules, prior_gain = archive
    actor = coded.restore(reference, trials.span - 1, rules, evidence=True)
    if (trials.available() < 2 * QUICK_REPEATS or coded.roles(observations[0]) != actor.base.role
            or not forecast_matches(actor.base, *observations)):
        return ()
    (tag, specification, (offset, response)), empty = rules[0]
    alternative = (((tag, specification, (offset, -response)), empty),)
    bank = rules, alternative
    policies = actor, coded.restore(reference, trials.span - 1, alternative, evidence=True)
    order = [0, 1] * QUICK_REPEATS
    Random(f'{seed}:clock-target-order').shuffle(order)
    returns = [], []
    for index in order:
        sample = trials.sample(policies[index], 'clock_target_rebinding')
        if sample is None:
            return ()
        returns[index].append(sample[1])
    estimates = [mean(history) - trials.floor for history in returns]
    best = max(range(len(bank)), key=estimates.__getitem__)
    return bank[best] if prior_gain > 0. and estimates[best] >= RETAINED_GAIN * prior_gain else ()


def fit(self, world, reference, capability, deadline, seed, floor, score):
    memory = getattr(self, 'clock_policy_archive', None) if self.clock_archive_enabled else None
    if self.renewal.failed or self.graph_archive:
        return BASE_FIT(self, world, reference, capability, deadline, seed, floor, score)
    start = world.spent
    commands = tuple(sorted(set(capability.allowed_commands) - {reference.fallback}))
    reserve = previous.existing.REPAIR_CHALLENGES * (len(capability.catalogue.names) - 1) * (world.interface.horizon + 1)
    cutoff = deadline - reserve
    trial_class = control.Trials
    trials = trial_class(world, capability, cutoff, floor, score)
    if len(commands) < 2 or trials.available() < PREVIEW:
        return BASE_FIT(self, world, reference, capability, deadline, seed, floor, score)

    collected = [trials]

    def record(*args, **kwargs):
        acquired = trial_class(*args, **kwargs)
        collected.append(acquired)
        return acquired

    candidate, rebound = (), False
    with patch.object(world, 'discovery_scope', True):
        sample = examine(trials, reference, commands, seed)
        if sample is not None and memory is not None:
            candidate = refresh(trials, reference, seed, memory, sample)
            rebound = bool(candidate)
        if sample is not None and not candidate and trials.clean:
            with patch.object(control, 'Trials', record):
                bank, _ = coded.nominate(world, reference, capability, cutoff, seed)
            candidate = bank[coded.CONDITIONED]
    source = tuple(receipt for batch in collected for receipt in batch.receipts)
    details = dict(start=start, source=source, fit_charge=world.spent - start)
    if details['fit_charge'] != sum(item[2] for item in source):
        raise ValueError('the clock role route must charge its preview and fitting trials')
    if any(not batch.clean for batch in collected):
        return (), 'mode_mismatch', dict(details, route='clock_role_invalid_scope')
    if candidate:
        details.update(route=coded.TAG, structured_candidate=coded.TAG,
                       clock_archive='rechecked' if rebound else 'discovered')
        refusal = previous.existing.repair_challenge(world, reference, capability, deadline, seed, floor, score, details)
        if refusal is not None:
            if refusal == 'command_pair_pressure_loss':
                self.renewal.fault_seen = True
            return (), 'mode_mismatch' if refusal == 'mode_mismatch' else 'complete', dict(details, route=refusal)
        return control.proposal(candidate), 'complete', details

    proposal, status, inherited = BASE_FIT(self, world, reference, capability, deadline, seed, floor, score)
    combined = source + tuple(inherited['source'])
    if world.spent - start != sum(item[2] for item in combined):
        raise ValueError('fit must charge preview and inherited evidence exactly once')
    return proposal, status, dict(inherited, start=start, source=combined, fit_charge=world.spent - start)


def admitted(self, candidate, proof, ordinary, floor):
    BASE_ADMITTED(self, candidate, proof, ordinary, floor)
    rules = candidate[2]
    if rules[0][0][0] == coded.TAG:
        returns = [raw for mode, raw, _, _ in proof['entry_evidence'] if mode == ordinary]
        self.clock_policy_archive = rules, mean(returns) - floor


class Renewal(previous.Renewal):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.clock_role_misses = 0

    def pair_wrapper(self, pair):
        parent = super().pair_wrapper(pair)

        def collect(native, checked, baseline, policy, mode, order, score, floor):
            start, changed = self.world.spent, policy is not self.last
            outcome = parent(native, checked, baseline, policy, mode, order, score, floor)
            actor = getattr(policy, 'base', None)
            if isinstance(actor, coded.Policy):
                if changed:
                    self.last, self.through, self.clock_role_misses = policy, start, 0
                self.active = checked, policy, score
                trial, _, reference, _, receipts = outcome
                if (self.motion_watch and trial is not None and reference is not None
                        and mode == self.capability.catalogue.ordinary and all(valid for _, valid in receipts)):
                    sample = measurements(((trial, 0.),))
                    matches = sample is not None and forecast_matches(actor, *sample)
                    self.clock_role_misses = 0 if matches else self.clock_role_misses + 1
            return outcome

        return collect

    def watch_type(self, watch):
        parent, monitor = super().watch_type(watch), self

        class Watch(parent):
            def alarm(self, candidate, baseline):
                cause = super().alarm(candidate, baseline)
                if cause is not None:
                    return cause
                if monitor.clock_role_misses >= 2:
                    monitor.clock_role_misses = 0
                    return 'clock_context_motion_changed'
                return None

        return Watch

    def probe(self, number, seed):
        if self.probe_pairs and self.active and isinstance(getattr(self.active[1], 'base', None), coded.Policy):
            return self.test_circuit(number, seed)
        return super().probe(number, seed)


def run(*args, clock_archive=True, **kwargs):
    with (patch.multiple(previous, fit=fit, admitted=admitted, restore_local=restore_local, Renewal=Renewal),
          patch.object(previous.existing.Learner, 'clock_archive_enabled', clock_archive, create=True)):
        return BASE_RUN(*args, **kwargs)
