"""Offer a clocked terminal-credit policy using only ordinary protected readings."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from importlib import import_module
from itertools import product
from math import isqrt
from pathlib import Path
from unittest.mock import patch

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import command_readout_evidence_development as readout
from wide_transfer import live_recipe_probe_excitation_development as prior
from wide_transfer import ordinary_readout_credit_development as ordinary
from wide_transfer import recipe_probe_excitation_development as probes


BASE, FACTORED = ARMS = prior.BURSTS, 'live_ordinary_factored_terminal_credit'
MODE = 'ordinary_factored_terminal_credit'
NAME = 'group_numeric_readout'
NAMESPACE = 'engineering-live-ordinary-readout-credit'
DRAWS = range(2304030, 2304038)
SEARCH_RESIDUE = 65_536
MAX_SCALES = 24
LAWS = *ordinary.credit.LAWS, 'aliased', 'misdirected'
service, live = prior.service, prior.service.live
proposals = service.frame.previous.phase.proposals


class Geometry(ordinary.credit.Geometry):
    def __init__(self, fields, observations=(), *, tags=None):
        super().__init__(fields, observations, tags=tags)
        if self.count == 1 and self.radix > 32:
            pairs = [(x, self.inner // x) for x in range(1, isqrt(self.inner) + 1) if self.inner % x == 0]
            scales = sorted({factor for factors in pairs for factor in factors if factor > 1})
            self.scales = scales if len(scales) <= MAX_SCALES else [scales[i * (len(scales) - 1) // (MAX_SCALES - 1)]
                                                                 for i in range(MAX_SCALES)]
        else:
            self.scales = ()

    def residual_axes(self, remainder):
        if not self.scales:
            return super().residual_axes(remainder)
        return [2. * (remainder % scale) / (scale - 1) - 1. for scale in self.scales]


class Policy(ordinary.credit.FactoredPolicy):
    def contradiction(self, _state, _command, outcome):
        return not outcome.done and self.geometry.features(self.start(outcome.observation)) is None

    def record(self):
        return dict(fields=self.geometry.fields, tags=tuple(self.geometry.tags), weights=self.weights.tolist(),
                    commands=self.commands, fallback=self.fallback)


def restore(underlying, reference, horizon, rules, *, evidence=False):
    tag, mode, payload = rules[0][0]
    if tag != live.TAG or mode != MODE:
        return service.restore(underlying, reference, horizon, rules, evidence=evidence)
    fields, tags, weights, commands = payload
    geometry = Geometry(tuple(map(tuple, fields)), tags=tags)
    return live.DeadlineController(Policy(geometry, np.asarray(weights), tuple(commands), reference.fallback))


def executable(candidate):
    actor = candidate.base
    if not isinstance(actor, Policy):
        return ORIGINAL_EXECUTABLE(candidate)
    payload = actor.geometry.fields, tuple(actor.geometry.tags), tuple(map(tuple, actor.weights.tolist())), actor.commands
    return (((live.TAG, MODE, payload), ()),)


ORIGINAL_EXECUTABLE = service.executable


def select_layout(histories, commands, fallback):
    scout = probes.reads(histories[:readout.FITTING], fallback)
    training, validating = (readout.tape(scout[fold::2], commands) for fold in (0, 1))
    if training is None or validating is None or not training[0].size or not validating[0].size:
        return None
    evidence = []
    for index, lag in enumerate(readout.LAGS):
        active = readout.fields(training[0], training[1][:, index], len(commands), search_residue=SEARCH_RESIDUE)
        stable = [field for field in active if readout.check(field, validating[0], validating[1][:, index]) == 1.0]
        evidence.append((lag, 0, 0, stable))
    observed = {word for words, actions, _ in histories
                for word, action in zip(words[:len(actions)], actions, strict=True) if action in commands}
    layout = ordinary.proposal_layouts(evidence, observed)
    return Geometry(layout[0].fields, tags=tuple(layout[0].tags)) if layout else None


class Attempt(prior.Attempt):
    def propose(self, trials, reference, commands, seed):
        propose = proposals.propose
        start = len(self.events)
        layout = None

        def with_numeric(histories, allowed, fallback_policy, horizon, floor, child_seed):
            nonlocal layout
            candidates, status = propose(histories, allowed, fallback_policy, horizon, floor, child_seed)
            if any(name.startswith('group_') for name in candidates):
                return candidates, status
            layout = select_layout(histories, allowed, fallback_policy.fallback)
            if layout is not None:
                weights, _ = ordinary.credit.fit_factored(histories, layout, None, allowed, horizon)
                candidates[NAME] = live.DeadlineController(Policy(layout, weights, allowed, fallback_policy.fallback))
            return candidates, status

        with patch.object(proposals, 'propose', with_numeric), patch.object(service, 'executable', executable):
            policy, reason = super().propose(trials, reference, commands, seed)
        if layout is not None and len(self.events) > start:
            event = self.events[-1]
            event['numeric_screen'] = any(name == NAME for name, _ in event['measured'])
            event['numeric_nomination'] = bool(policy and policy[0][0][1] == MODE)
        return policy, reason


def collect(design, identity, arm, namespace):
    if arm == BASE:
        return prior.collect(design, identity, prior.BURSTS, namespace)
    if arm != FACTORED:
        raise ValueError('choose one of the two ordinary readout credit arms')
    method = Attempt()
    with patch.object(service.frame.parents, 'restore', restore), patch.object(live, 'fit', service.checked_fit):
        header, trace = service.frame.parents.collect(design, identity, arm, method=method, namespace=namespace)
    if not trace.get('refused'):
        trace['recipe_excitation'] = method.excitation
    return header, trace


def paired(design, identity, namespace=NAMESPACE):
    header, baseline = collect(design, identity, BASE, namespace)
    matched, factored = collect(design, identity, FACTORED, namespace)
    if header != matched:
        raise ValueError('the learner arms require the same edit schedule and evaluation clocks')
    return dict(header, arms={BASE: baseline, FACTORED: factored})


def evaluate(case):
    module, identity = case
    row = paired(import_module(module), identity)
    receipts = service.trace_receipts(row)
    for item in receipts:
        trace = row['arms'][item['arm']]
        if item['refused']:
            continue
        screens = [event for event in trace['binding_events'] if event.get('numeric_screen')]
        starts = {event['start'] for event in screens if event.get('numeric_nomination')}
        after = [trial for trial in trace['trials'] if trial['start'] in starts and trial['approval']]
        item.update(numeric_screens=len(screens), numeric_approvals=len(after),
                    fresh_numeric_approvals=sum(trial['start'] >= row['switch'] and bool(trial['repair_challenges'])
                                                for trial in after))
    return receipts


def engineering(smoke=False):
    from wide_transfer import live_recipe_excitation_external as external
    from wide_transfer.live_recipe_excitation_external_tasks import AMAZONS, BUOYANCY

    draws = DRAWS[:1] if smoke else DRAWS
    laws = ordinary.credit.LAWS if smoke else LAWS
    for family, law, draw in product(readout.FAMILIES, laws, draws):
        yield readout.FAMILIES[family].__name__, (family, law, draw)
    secondary = [(AMAZONS, 'actions'), (BUOYANCY, 'objective')]
    if not smoke:
        secondary.extend(product((AMAZONS, BUOYANCY), ('aliased', 'misdirected')))
    for family, law in secondary:
        for draw in draws:
            yield external.__name__, (family, law, draw)
    for law in external.regimes(external.REFUSAL):
        yield external.__name__, (external.REFUSAL, law, draws[0])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for rows in pool.map(evaluate, engineering(args.smoke)) for row in rows])
