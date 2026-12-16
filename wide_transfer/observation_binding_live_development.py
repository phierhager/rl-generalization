"""Compare checked observation binding and fresh return fitting through live admission."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
from hashlib import sha256
from importlib import import_module
from pathlib import Path
from random import Random
from statistics import mean
from unittest.mock import patch

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import observation_binding_development as binding
from wide_transfer import history_refinement_live_development as inherited


COLD, BIND, CHECK = ARMS = 'fresh_return_fit', 'verified_readout_binding', 'binding_with_relative_gain_screen'
TAG = 'checked_observation_archive'
NAMESPACE = 'disclosed-live-observation-binding'
SOURCE = 48
live, model, routing = inherited.live, binding.model, binding.ReferenceRoute
prior = live.boundary.prior
BASE_ADMITTED = prior.admitted
BASE_NOMINATE = partial(inherited.nominate, arm=inherited.MORE)


def rules(fit, commands, mapping=None):
    features, weights = fit
    payload = (tuple(features.labels), tuple(tuple(map(float, row)) for row in weights), commands,
               tuple(mapping.items()) if mapping is not None else None)
    return (((live.TAG, TAG, payload), ()),)


class CheckedRoute(routing):
    def __init__(self, local, reference, features, specification):
        super().__init__(local, reference, lambda state: state[0] != features.unknown)
        self.specification = specification

    def record(self):
        return dict(observation_binding=self.specification, fallback=self.fallback)

    def contradiction(self, _state, _command, _outcome):
        return False


def restore(underlying, reference, horizon, policy, *, evidence=False):
    tag, mode, payload = policy[0][0]
    if tag != live.TAG or mode != TAG:
        return inherited.restore(underlying, reference, horizon, policy, evidence=evidence)
    words, weights, commands, mapping = payload
    features = model.PublicFeatures({word: index for index, word in enumerate(words)})
    local = binding.BoundHistory(features, np.asarray(weights), commands, reference.fallback,
                                 None if mapping is None else dict(mapping))
    return live.DeadlineController(CheckedRoute(local, reference, features, policy))


@dataclass
class Archive:
    source: tuple = ()
    fit: tuple = ()
    commands: tuple = ()


class Attempt:
    def __init__(self, arm):
        self.arm = arm
        self.archive = Archive()
        self.pending = None
        self.events = []

    def admitted(self, learner, candidate, proof, ordinary, floor):
        BASE_ADMITTED(learner, candidate, proof, ordinary, floor)
        if self.pending is None:
            return
        expected, source = self.pending
        if candidate[2] == expected:
            self.archive = source
            self.pending = None

    def propose(self, trials, reference, commands, seed):
        archived = self.archive.fit and self.archive.commands == commands
        count = binding.CURRENT if archived else SOURCE
        if trials.available() < count + binding.SCREEN:
            return (), 'binding_budget_limited'
        start = trials.world.spent
        horizon = trials.span - 1
        logger = live.DeadlineController(binding.exploration.Repeated(commands, reference.fallback, f'{seed}:binding-scout'))
        collected = tuple(live.histories(trials.gather(logger, count, 'observation_binding_scout')))
        if len(collected) != count:
            return (), 'binding_scope_unverified'
        fresh = model.fit_returns(collected, commands, model.HISTORY, horizon)
        anchor = archived and self.arm != COLD
        mapping = {}
        if anchor:
            vocabulary = self.archive.fit[0].labels
            old, new = self.archive.source, collected
            bindings = [binding.identify(binding.profiles(old[fold::2], commands, horizon, vocabulary),
                                         binding.profiles(new[fold::2], commands, horizon)) for fold in (0, 1)]
            mapping = {current: previous for current, previous in bindings[0].items()
                       if bindings[1].get(current) == previous}
        fresh_rules = rules(fresh, commands)
        seen_edit = any(current != previous for current, previous in mapping.items())
        planned = {'fresh': fresh_rules}
        if seen_edit:
            planned['bound'] = rules(self.archive.fit, commands, mapping)
        kind = 'bound' if seen_edit else 'fresh'
        order = [kind] * binding.SCREEN
        if seen_edit and self.arm == CHECK:
            order = ['fresh', 'bound'] * (binding.SCREEN // 2)
            Random(f'{seed}:relative-binding-screen').shuffle(order)
        actors = {name: restore(None, reference, horizon, program) for name, program in planned.items()}
        paid = {name: [] for name in planned}
        for name in order:
            checked = trials.sample(actors[name], 'observation_binding_return_screen')
            if not checked:
                return (), 'binding_scope_unverified'
            paid[name].append(checked[1])

        scores = {name: mean(samples) for name, samples in paid.items() if samples}
        if len(scores) == 2:
            kind = max(planned, key=scores.__getitem__)
        accepted = scores[kind] >= trials.floor + binding.SCREEN_GAIN * (1. - trials.floor)
        event = dict(start=start, mode=kind, accepted=accepted, source=not bool(archived), binding=seen_edit,
                     matches=len(mapping), charge=trials.world.spent-start, measured=tuple(scores.items()))
        self.events.append(event)
        chosen = planned[kind]
        if accepted and kind == 'fresh':
            self.pending = chosen, Archive(collected, fresh, commands)
        return (chosen, f'observation_binding_{kind}') if accepted else ((), 'observation_binding_declined')

    def nominate(self, trials, reference, commands, seed, mode, *, exploration=None):
        self.pending = None
        proposal, stage = self.propose(trials, reference, commands, seed)
        if proposal or not trials.clean:
            return proposal, stage
        return BASE_NOMINATE(trials, reference, commands, seed, mode, exploration=exploration)


def collect(design, identity, arm, namespace):
    method = Attempt(arm)

    def admitted(learner, candidate, proof, ordinary, floor):
        method.admitted(learner, candidate, proof, ordinary, floor)

    with (patch.multiple(live, nominate=method.nominate, restore=restore), patch.object(prior, 'admitted', admitted)):
        header, trace = live.collect(design, identity, live.HISTORY, namespace)
    if not trace.get('refused'):
        trace['binding_events'] = method.events
    return header, trace


def evaluate_on(design, identity, namespace=NAMESPACE):
    family, law, draw = identity
    shared, output = None, []
    for arm in ARMS:
        header, trace = collect(design, identity, arm, namespace)
        if shared is not None and header != shared:
            raise ValueError('compare service rules on the same world and edit clocks')
        shared = header
        wire = json.dumps(trace, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
        row = dict(family=family, law=law, draw=draw, arm=arm, spent=trace['spent'], refused=bool(trace.get('refused')),
                   trace_sha256=sha256(wire).hexdigest())
        if not trace.get('refused'):
            stages = trace['binding_events']
            bound = {event['start'] for event in stages if event['mode'] == 'bound' and event['accepted']}
            approvals = [trial for trial in trace['trials'] if trial['approval'] and trial['route'] == live.TAG]
            repaired = [trial['finish'] - header['switch'] for trial in approvals if trial['start'] >= header['switch']]
            row.update({phase: trace['scores'][phase]['gain'] for phase in ('early', 'sampled', 'final')})
            row.update(cumulative=trace['cumulative_gain'], exposed=trace['exposed'], raw=trace['any_raw_loss'],
                       paid=trace['paid_loss'], scope=trace['scope_failure'], final_active=trace['scores']['final']['active'],
                       assessment_loss=any(score['raw_loss'] for score in trace['scores'].values()), attempts=len(stages),
                       short=sum(not event['source'] for event in stages), proposed_bindings=sum(event['binding'] for event in stages),
                       distinct_bindings=sum(event['matches'] for event in stages), bound_selected=len(bound),
                       bound_approved=sum(trial['start'] in bound for trial in approvals),
                       bound_repaired=sum(trial['start'] in bound and trial['start'] >= header['switch'] for trial in approvals),
                       repair_delay=min(repaired, default=None), binding_charge=sum(event['charge'] for event in stages),
                       fit_charge=sum(trial['fit_charge'] for trial in trace['trials']),
                       audit_charge=sum(trial['audit_charge'] for trial in trace['trials']))
        output.append(row)
    return output


def evaluate(case):
    design, identity = case
    return evaluate_on(import_module(design), identity)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--first-draw', type=int, required=True)
    parser.add_argument('--draws', type=int, default=8)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for group in pool.map(evaluate, binding.cases(args.first_draw, args.draws)) for row in group])
