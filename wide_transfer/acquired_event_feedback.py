"""Learn feedback that depends on observations reached by an earlier action."""

from functools import partial
from hashlib import sha256
from itertools import product
import json
from random import Random
from statistics import mean
from unittest.mock import patch

from wide_transfer import persistent_event_feedback as events
from wide_transfer import persistent_event_feedback_development as comparison
from wide_transfer import persistent_event_recovery as portfolio
from wide_transfer import recurrent_randomized_service as established
from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.exploration_gate_development import permits_exploration
from wide_transfer.recurrent_option_learning import ANY, MIN_GAIN, discover, pressures
from wide_transfer.reset_receipt_development import authenticated_reset
from wide_transfer.transport_learner import CheckedTrials


SURVEY_RESETS, ANCHOR_RESETS = 4, 16
MIN_NOVEL_VISITS = 6
ACQUISITION_CONTEXTS = 6


def novel_groups(passive, active, minimum):
    """Require independently recurring observations absent from the reference."""
    seen = set().union(*map(set, passive))
    groups = events.disjoint_event_groups(active[::2], active[1::2], min_episodes=minimum, tolerance=1)
    return tuple(group for group in groups if seen.isdisjoint(group))


def surveyed_programs(world, reader, reference, capability, programs, passive, deadline, floor, score, seed):
    cap = reader.interface.horizon+1
    ordinary = capability.catalogue.ordinary
    remaining = (deadline-reader.spent)//(cap*SURVEY_RESETS)
    policies = list(programs)[:max(0, remaining)]
    samples = {rules: [] for rules in policies}
    assignments = Random(f'acquisition-survey:{seed}')
    for _ in range(SURVEY_RESETS):
        assignments.shuffle(policies)
        for rules in policies:
            policy = established.control(reference, reader.interface.horizon, rules, evidence=True)
            trial, raw, _, verified = authenticated_reset(world, reader, policy, ordinary, floor, score)
            if not verified:
                raise events.reached.UnverifiedReset
            samples[rules].append((raw, events.readings(trial)))
    results = []
    for rules, records in samples.items():
        payoffs, histories = zip(*records, strict=True)
        gain = mean(payoffs) - floor
        if min(payoffs) >= floor and gain >= MIN_GAIN:
            groups = novel_groups(passive, histories, 1)
            results.append((gain, rules, len(groups)))
    return results, sum(map(len, samples.values()))


def _build(world, reference, capability, deadline, seed, floor, score, *, contextual):
    if capability is None or not permits_exploration(world.interface, floor):
        raise ValueError('acquisition fitting requires authenticated protected exploration')
    start = world.spent
    reader = CheckedTrials(EvidenceEpisodes(world, world.read_before_action))
    horizon, cap = reader.interface.horizon, reader.interface.horizon + 1
    passive, evidence, measured = [], [], {}

    def capture(trial):
        passive.append((trial.observation, *(step.observation for _, _, step in trial.trace if not step.done)))
        evidence.append(trial)
        measured[id(trial)] = score(trial)
        return measured[id(trial)]

    keys, actions = discover(world, reference, capability, deadline, floor, capture)
    discovery_charge = world.spent-start
    prefixes = [sequence[:2] for sequence in passive if len(sequence) >= 2]
    if established.supported_split(prefixes) is not None or portfolio.recurrent_group(passive):
        def shared_discovery(_world, _reference, _capability, _deadline, _floor, observer):
            for trial in evidence:
                observer(trial)
            return keys, actions

        def recorded_score(trial):
            identity = id(trial)
            return measured[identity] if identity in measured else score(trial)

        with patch.object(established, 'discover', shared_discovery):
            choices, status, receipt = portfolio.build(world, reference, capability, deadline, seed, floor, recorded_score)
        return choices, status, dict(receipt, start=start, global_charge=receipt['global_charge']+discovery_charge,
                                     shared_discovery_charge=discovery_charge)

    log = dict(start=start, discovery_charge=world.spent-start, global_charge=world.spent-start, surveyed=0, candidates=0, groups=(),
               anchor_charge=0, fit_charge=0, scope_charge=0, acquired=False, event_probes=0,
               event_history_keys=0, event_positive_probes=0, event_raw_losses=0, event_pressure_rejected=False)
    scope = (len(pressures(capability))-1)*established.PRESSURE_RESETS
    review = scope + 2*established.SELECTION_RESETS
    fit_minimum = events.PILOT_RESETS + events.MIN_FIT_RESETS
    ordinary = capability.catalogue.ordinary
    try:
        survey_end = deadline-(ANCHOR_RESETS+fit_minimum+review+scope)*cap
        sequences = [(action,) for action in actions] + [(a, b) for a, b in product(actions, repeat=2) if a != b]
        programs = [((ANY, sequence),) for sequence in sequences]
        choices, surveyed = surveyed_programs(world, reader, reference, capability, programs, passive,
                                               survey_end, floor, score, seed)
        log.update(surveyed=surveyed, candidates=len(choices), global_charge=world.spent-start)
        if not choices:
            return (), 'complete', log
        gain, fallback, _ = min(choices, key=lambda item: (-item[0], item[1]))
        contexts = [key for key in keys if key[0] == 0][:ACQUISITION_CONTEXTS]
        variations = [((key, (action,)), *fallback) for key, action in product(contexts, actions)
                      if (action,) != fallback[0][1]]
        augmented, measured = surveyed_programs(world, reader, reference, capability, variations, passive,
                                                 survey_end, floor, score, f'{seed}:conditioned')
        _, continuation, _ = min((*choices, *augmented), key=lambda item: (not item[2], -item[0], item[1]))
        log.update(surveyed=surveyed+measured, candidates=len(choices)+len(augmented), global_charge=world.spent-start)
        policy = established.control(reference, horizon, continuation, evidence=True)
        anchor_start = world.spent
        histories, returns = [], []
        for _ in range(ANCHOR_RESETS):
            trial, raw, _, verified = authenticated_reset(world, reader, policy, ordinary, floor, score)
            if not verified:
                raise events.reached.UnverifiedReset
            if raw < floor:
                log.update(anchor_charge=world.spent-anchor_start, global_charge=world.spent-start)
                return (), 'complete', log
            histories.append(events.readings(trial))
            returns.append(raw)
        groups = novel_groups(passive, histories, MIN_NOVEL_VISITS)
        log.update(anchor_charge=world.spent-anchor_start, global_charge=world.spent-start, groups=groups, acquired=bool(groups))
        baseline = (mean(returns)-floor if continuation == fallback else gain, 'acquisition-continuation', fallback)
        active_reference = established.control(reference, horizon, continuation, evidence=False)
        before_fit = world.spent
        fitted, support = events.sample_assignments(
            world, reader, active_reference, capability, events.EventMemory(groups), (None,*actions), floor, score,
            deadline-(review+scope)*cap, seed, pilot_resets=events.PILOT_RESETS,
            max_keys=events.MAX_CONTEXTS, max_fits=events.MAX_FIT_RESETS, reference_histories=histories)
        log.update(fit_charge=world.spent-before_fit, event_probes=len(fitted), event_history_keys=len(support),
                   event_positive_probes=sum(probe.raw > floor for probe in fitted),
                   event_raw_losses=sum(probe.raw < floor for probe in fitted))
        if fitted:
            probes = [(probe.assignment.seed, probe.raw,
                       sorted(probe.assignment.choices.items(), key=lambda entry: events.stable_key(entry[0])))
                      for probe in fitted]
            serialized = json.dumps((groups, continuation, histories, list(support.items()), probes), separators=(',', ':'))
            log['acquisition_fit_sha256'] = sha256(serialized.encode()).hexdigest()
        dynamic, pooled_rules = events.project_effects(fitted, support, (None,*actions))
        commands = dynamic if contextual else pooled_rules
        review_at = world.spent
        choice = None
        fallback_allowed = True
        with patch.object(established, 'control', comparison.control):
            if commands:
                challenger = events.encode_policy(groups, commands, continuation)
                candidate_gain, fallback_allowed = established.shortlist(world, reader, reference, capability, challenger,
                                                                           fallback, floor, score, seed)
                if candidate_gain is not None:
                    if established.screen(world, reader, reference, capability, challenger, floor, score, seed):
                        choice = candidate_gain, 'acquisition-feedback', challenger
                    else:
                        log['event_pressure_rejected'] = True
            if choice is None and fallback_allowed and baseline[0] >= MIN_GAIN:
                if established.screen(world, reader, reference, capability, fallback, floor, score, seed):
                    choice = baseline
        log['scope_charge'] = world.spent-review_at
        if world.spent > deadline:
            raise ValueError('the acquisition fit spent beyond its protected budget')
        return (choice,) if choice is not None else (), 'complete', log
    except events.reached.UnverifiedReset:
        log['fit_charge'] = world.spent-start-log['global_charge']-log['scope_charge']
        return (), 'mode_mismatch', log


pooled = partial(_build, contextual=False)
retained = partial(_build, contextual=True)
