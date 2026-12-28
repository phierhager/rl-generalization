"""Offer a checked decision state through the unchanged live admission and repair service."""

from dataclasses import dataclass
from functools import partial
from importlib import import_module
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from wide_transfer import approval_freshness_attribution as freshness
from wide_transfer import checked_cyclic_readout as readout
from wide_transfer import checked_cyclic_repair as repair
from wide_transfer import checked_cyclic_return as state
from wide_transfer import live_action_history_scope_runner as previous
from wide_transfer.local_scope_checked_state import CheckedScope
from wide_transfer.panel import REGIMES


CONTROL, RAW, PRIMARY = ARMS = previous.PRIMARY, 'checked_state_raw_readings', 'checked_state_recurrence'
ENGINEERING, SHARDS = 2320699, previous.SHARDS
DRAWS = tuple(range(2320700, 2321724))
NAMESPACE = 'held-out-live-checked-decision-state'
PAYLOAD = 'checked_cyclic_decision_state'
learner, harness = previous.learner, previous.harness
replicated = previous.prior
ORIGINAL_ATTEMPT, ORIGINAL_EXECUTABLE, ORIGINAL_RESTORE = learner.Attempt, learner.executable, learner.restore


@dataclass(frozen=True)
class Offer:
    controller: state.Candidate
    vocabulary: tuple | None
    reward: tuple | None


class LiveCheckedScope(CheckedScope):
    def __init__(self, offer, reference):
        super().__init__(offer.controller, reference, offer.vocabulary)
        self.reward = offer.reward


def candidate(features, weights, commands, reference, local):
    if isinstance(features, Offer):
        return LiveCheckedScope(features, reference)
    return previous.ActionCandidate(features, weights, commands, reference, local)


def executable(controller):
    actor = controller.base
    if not isinstance(actor, LiveCheckedScope):
        with patch.object(learner, 'Candidate', previous.ActionCandidate):
            return ORIGINAL_EXECUTABLE(controller)
    fitted = actor.fitted
    checked = fitted.features.fitted
    r = checked.readout
    representation = (r.modulus, r.origin, r.step, r.alphabet, r.censored, r.width, r.groups, tuple(sorted(r.cues)))
    transitions = tuple((cue, command, checked.changes[cue, command])
                        for cue in sorted(r.cues) for command in fitted.commands)
    payload = (PAYLOAD, representation, transitions, checked.checks, checked.action_blind_checks,
               checked.equivalent_models, tuple(sorted(fitted.choices.items())),
               tuple(map(tuple, fitted.weights.tolist())), fitted.commands, fitted.features.reference,
               actor.vocabulary, actor.reward)
    return (((learner.live.TAG, learner.MODE, payload), ()),)


def projected(rules):
    if not rules:
        return False
    tag, mode, detail = rules[0][0]
    return tag == learner.live.TAG and mode == learner.MODE and bool(detail) and detail[0] == PAYLOAD


def unpack(rules):
    (_, representation, transitions, checks, blind, models, choices, weights,
     commands, anchor, vocabulary, reward) = rules[0][0][2]
    r = readout.Readout(*representation[:-1], frozenset(representation[-1]))
    changes = {(cue, command): shift for cue, command, shift in transitions}
    fitted = readout.CheckedReadout(r, changes, tuple(checks), tuple(blind), models)
    features = state.Features(fitted, commands, anchor)
    weights = np.asarray(weights)
    if weights.shape != (r.size + 1, len(commands)):
        raise ValueError('the certified state weights must match its readout and commands')
    actor = state.Candidate(features, weights, {direction: tuple(indices) for direction, indices in choices}, tuple(commands))
    return Offer(actor, tuple(vocabulary) if vocabulary is not None else None, tuple(reward) if reward is not None else None)


def restore(underlying, reference, horizon, rules, *, evidence=False):
    if not projected(rules):
        with patch.object(learner, 'Candidate', previous.ActionCandidate):
            return ORIGINAL_RESTORE(underlying, reference, horizon, rules, evidence=evidence)
    return learner.live.DeadlineController(LiveCheckedScope(unpack(rules), reference))


class Attempt(ORIGINAL_ATTEMPT):
    def __init__(self, lags, *, local):
        super().__init__(lags, local=local)
        self.state_archive = None

    def admitted(self, active, candidate, proof, ordinary, floor):
        super().admitted(active, candidate, proof, ordinary, floor)
        if projected(candidate[2]):
            self.state_archive = unpack(candidate[2])

    def propose(self, trials, reference, commands, seed):
        before = len(self.events)
        rules, status = super().propose(trials, reference, commands, seed)
        if len(self.events) > before:
            self.events[-1]['state_nomination'] = bool(rules and projected(rules))
        return rules, status


def collect(panel, identity, arm):
    if arm == CONTROL:
        with patch.object(previous, 'NAMESPACE', NAMESPACE):
            return previous.collect(panel, identity, CONTROL)
    if arm not in ARMS:
        raise ValueError('select a registered decision-state comparison arm')
    original_fit, offers, attempt = previous.development.action_capacity, [], None

    def new_attempt(lags, *, local):
        nonlocal attempt
        attempt = Attempt(lags, local=local)
        return attempt

    def fit(data, commands, task, law, horizon, vocabulary, *, labels):
        public, weights = original_fit(data, commands, task, law, horizon, vocabulary, labels=labels)
        archive = attempt.state_archive
        old, reward = (archive.controller, archive.reward) if archive else (None, None)
        fitted, successor_reward, reused = repair.fit(data, commands, horizon, old, reward)
        offers.append(dict(retained=len(public.labels), added=max(0, len(public.labels) - vocabulary),
                           fitted_state=fitted is not None, reused_state_payoff=reused, resets=len(data)))
        if fitted is None:
            return public, weights
        known = tuple(public.labels) if arm == RAW else None
        return Offer(fitted, known, successor_reward), fitted.weights

    with (patch.multiple(learner, panel=panel, Candidate=candidate, Attempt=new_attempt,
                         executable=executable, restore=restore),
          patch.object(learner.verified_guard.prior, 'capacity', fit)):
        header, trace = learner.collect(identity, replicated.FIXED, NAMESPACE)
    if offers:
        trace['replicated_offers'] = offers
    return header, trace


def evaluate_case(name, identity):
    panel = import_module(name)
    header, traces = None, {}
    for arm in ARMS:
        observed, trace = collect(panel, identity, arm)
        if header is not None and observed != header:
            raise ValueError('all state-support arms must share scope, edit and assessment clocks')
        header, traces[arm] = observed, trace
    return dict(header, arms=traces)


def cell(panel, rows, arm):
    with (patch.multiple(replicated, ARMS=ARMS, CONTROL=CONTROL, FIXED=RAW, PRIMARY=PRIMARY),
          patch.object(replicated.prior.disclosed, 'CONTROL', CONTROL)):
        result = replicated.cell(panel, rows, arm)
    states = fresh = carried = 0
    floor = panel.FAMILIES[result['family']].baseline
    for row in rows:
        trace = row['arms'][arm]
        events = trace.get('binding_events', ())
        starts = {event['start'] for event in events if event.get('state_nomination')}
        states += len(starts)
        if not starts or not trace['scores']['final']['active']:
            continue
        approval = max((trial for trial in trace['trials'] if trial['approval'] and trial['finish'] <= row['clocks']['final']),
                       key=lambda trial: trial['finish'])
        if approval['start'] in starts:
            stage = freshness.stages(row, trace, floor, 'final')
            fresh += stage == 'fresh_approval' and bool(approval['repair_challenges'])
            carried += stage == 'carried_checked'
    fitted = sum(bool(offer.get('fitted_state')) for row in rows for offer in row['arms'][arm].get('replicated_offers', ()))
    return dict(result, checked_state_fits=fitted, checked_state_nominations=states,
                state_final_fresh_checked=fresh, state_final_carried_checked=carried)


def verdict(panel, cells):
    with (patch.multiple(replicated, ARMS=ARMS, CONTROL=CONTROL, FIXED=RAW, PRIMARY=PRIMARY),
          patch.object(replicated.prior, 'CONTROL', CONTROL)):
        result = replicated.verdict(panel, cells)
    nominated = [row for row in cells if row['arm'] == PRIMARY and row['law'] in REGIMES
                 and panel.NOMINATIONS.get(row['family']) == row['law']]
    retained = [row for row in nominated
                if min(row[f'{clock}_{lift}'] for clock in ('sampled', 'final') for lift in ('lift', 'lift_vs_grouped')) >= .05
                and row['state_final_fresh_checked'] + row['state_final_carried_checked'] >= .10 * row['draws']]
    result['supported'] = sorted(row['family'] for row in retained)
    result['gates']['transfer'] = len(retained) >= 2
    result['transfer_joint_80'] = sum(row['sampled_joint_80'] and row['final_joint_80'] for row in retained)
    result['transfer_joint_90'] = sum(row['sampled_joint_90'] and row['final_joint_90'] for row in retained)
    result['passed'] = all(result['gates'].values())
    return result


def registration(panel):
    trial = SimpleNamespace(FAMILIES={family: SimpleNamespace(MEMORY_FAMILY=family) for family in panel.FAMILIES},
                            ARMS=ARMS, matrix=panel.matrix, case=partial(evaluate_case, panel.__name__))
    return patch.multiple(harness, SHARDS=SHARDS, trial=trial, seal=panel.lock, roster=panel.roster,
                          cell=partial(cell, panel), verdict=partial(verdict, panel))
