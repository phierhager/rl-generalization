"""Put additive terminal proposals behind the original live screens and admission."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from importlib import import_module
from itertools import product
from pathlib import Path
from unittest.mock import patch

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import additive_return_transition_development as offline
from wide_transfer import live_ordinary_readout_credit_development as base
from wide_transfer import live_recipe_excitation_external as previously
from wide_transfer.live_recipe_excitation_external_tasks import BUOYANCY


CONTROL, ADDITIVE, PLAN = ARMS = base.FACTORED, 'live_additive_terminal_reward', 'live_additive_two_step'
MODE = 'ordinary_additive_transition_plan'
NAMESPACE = 'engineering-live-additive-terminal-dynamics'
DRAWS = range(2308160, 2308176)
LAWS = 'stationary', 'dynamics', 'objective', 'observation', 'aliased', 'misdirected'
live, service, proposals = base.live, base.service, base.proposals



class CachedLookahead(offline.Lookahead):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.cached_decisions = {}

    def action(self, state, remaining, abort=False):
        if abort or type(state) is not int:
            return self.fallback
        key = state, min(self.depth, max(0, remaining-2))
        if key not in self.cached_decisions:
            self.cached_decisions[key] = super().action(state, remaining)
        return self.cached_decisions[key]


def rules(candidate):
    actor = candidate.base
    if not isinstance(actor, offline.Lookahead):
        return base.executable(candidate)
    transitions = tuple(tuple(map(tuple, matrix.tolist())) for matrix in actor.transition)
    payload = (actor.geometry.fields, tuple(actor.geometry.tags), tuple(map(tuple, actor.weights.tolist())),
               actor.commands, (transitions, tuple(actor.lower.tolist()), tuple(actor.upper.tolist())), actor.depth)
    return (((live.TAG, MODE, payload), ()),)


def restore(underlying, reference, horizon, program, *, evidence=False):
    tag, mode, payload = program[0][0]
    if tag != live.TAG or mode != MODE:
        return base.restore(underlying, reference, horizon, program, evidence=evidence)
    fields, tags, weights, commands, transition, depth = payload
    geometry = base.Geometry(tuple(map(tuple, fields)), tags=tags)
    actor = CachedLookahead(geometry, np.asarray(weights), reference.fallback, tuple(commands),
                              tuple(map(np.asarray, transition)), depth)
    return live.DeadlineController(actor)


def candidate(history, geometry, commands, fallback, horizon, depth):
    features = offline.Features(geometry, commands, horizon)
    fitting = features.summaries(history)
    if fitting is None:
        return None
    state, moves, returns = fitting
    reward, _ = offline.fit_dual(np.column_stack((state, moves)), returns)
    state_weight, action_weight = reward[:state.shape[1]], reward[state.shape[1]:].reshape(-1, len(commands))
    if depth:
        forecast = offline.transition_fit(features.transitions(history))
        if forecast is not None:
            return CachedLookahead(geometry, state_weight[:, None]+action_weight, fallback, commands, forecast, depth)
    return base.Policy(geometry, action_weight, commands, fallback)


class Attempt(base.prior.Attempt):
    def __init__(self, arm):
        super().__init__()
        self.depth = 2 if arm == PLAN else 0

    def propose(self, trials, reference, commands, seed):
        previous = proposals.propose
        initial, offered = len(self.events), None

        def propose(history, allowed, reference_policy, horizon, floor, child_seed):
            nonlocal offered
            bank, status = previous(history, allowed, reference_policy, horizon, floor, child_seed)
            if any(name.startswith('group_') for name in bank):
                return bank, status
            layout = base.select_layout(history, allowed, reference_policy.fallback)
            if layout is not None:
                offered = candidate(history, layout, allowed, reference_policy.fallback, horizon, self.depth)
                if offered is not None:
                    bank[base.NAME] = live.DeadlineController(offered)
            return bank, status

        with patch.object(proposals, 'propose', propose), patch.object(service, 'executable', rules):
            program, stage = super().propose(trials, reference, commands, seed)
        if offered is not None and len(self.events) > initial:
            event = self.events[-1]
            event['numeric_screen'] = any(name == base.NAME for name, _ in event['measured'])
            event['numeric_nomination'] = bool(program and program[0][0][1] in (base.MODE, MODE))
            event['additive_depth'] = offered.depth if isinstance(offered, offline.Lookahead) else 0
        return program, stage


def collect(panel, identity, arm):
    if arm == CONTROL:
        return base.collect(panel, identity, base.FACTORED, NAMESPACE)
    method = Attempt(arm)
    with patch.object(service.frame.parents, 'restore', restore), patch.object(live, 'fit', service.checked_fit):
        header, trace = service.frame.parents.collect(panel, identity, arm, method=method, namespace=NAMESPACE)
    if not trace.get('refused'):
        trace['recipe_excitation'] = method.excitation
    return header, trace


def evaluate(case):
    name, identity = case
    panel = import_module(name)
    matched, arms = None, {}
    for arm in ARMS:
        header, arms[arm] = collect(panel, identity, arm)
        if matched is not None and header != matched:
            raise ValueError('match the edit and assessment clocks across additive-return comparisons')
        matched = header
    result = dict(matched, arms=arms)
    rows = service.trace_receipts(result)
    for entry in rows:
        trace = arms[entry['arm']]
        if entry['refused']:
            continue
        offers = [event for event in trace['binding_events'] if event.get('numeric_nomination')]
        approved = [item for item in trace['trials'] if item['approval']]
        edit_offers = {fit['start'] for fit in offers if fit['start'] >= result['switch']}
        repairs = [item for item in approved if item['start'] in edit_offers and item['repair_challenges']]
        entry.update(numeric_offers=len(offers), fresh_numeric_release=len(repairs),
                     early_numeric_release=sum(item['finish'] <= result['clocks']['early'] for item in repairs),
                     cumulative=trace['cumulative_gain'], exposed=trace['exposed'])
        numeric = {offer['start'] for offer in offers}
        for phase, clock in result['clocks'].items():
            at_clock = [trial for trial in approved if trial['finish'] <= clock]
            approval = at_clock[-1] if trace['scores'][phase]['active'] and at_clock else None
            entry[f'{phase}_numeric_carried'] = bool(approval is not None and approval['start'] in numeric
                                                    and approval['start'] < result['switch'])
            entry[f'{phase}_numeric_fresh'] = bool(approval is not None and approval['start'] in edit_offers)
    return rows


def cases(draws):
    panel = offline.previous.disclosed
    ordinary = [(panel.__name__, (family, law, draw)) for family, law, draw in
                product((offline.previous.FROST, offline.previous.DELTA), LAWS, draws)]
    ordinary.extend((previously.__name__, (BUOYANCY, law, draw)) for law, draw in product(('objective', 'observation'), draws))
    ordinary.extend((panel.__name__, (panel.REFUSAL, law, draws[0])) for law in ('aliased', 'misdirected'))
    return ordinary


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--workers', type=int, default=4)
    cli.add_argument('--smoke', action='store_true')
    args = cli.parse_args()
    roster = cases(DRAWS[:1] if args.smoke else DRAWS)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for group in pool.map(evaluate, roster) for row in group])
