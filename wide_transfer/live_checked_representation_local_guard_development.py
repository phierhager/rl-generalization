"""Use a wider protected-history offer within the original live candidate screen."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from pathlib import Path
from unittest.mock import patch

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import checked_representation_local_guard as verified_guard
from wide_transfer import live_checked_representation_external as panel
from wide_transfer import live_checked_representation_portfolio_development as portfolio


CONTROL, WIDE, LOCAL = ARMS = portfolio.PORTFOLIO, 'wider_public_return', 'local_reference_return'
MODE, NAMESPACE = 'wider_checked_public_history', 'disclosed-live-checked-history-scope'
CASES = (*verified_guard.CASES, ('continuous_electroosmotic_counterflow', 'observation'),
         ('irreversible_sorbent_column_packing', 'misdirected'), (panel.REFUSAL, 'unspecified'))
PILOT = range(2314540, 2314544)
SCREEN = 'observation_binding_return_screen'
model = verified_guard.prior.model
live = portfolio.build.live
proposals = portfolio.build.proposals
ORIGINAL_EXECUTABLE, ORIGINAL_RESTORE = portfolio.executable, portfolio.restore


class Candidate(verified_guard.Guard):
    def __init__(self, features, weights, commands, reference, local):
        actor = live.CheckedPolicy(features, weights, commands, reference.fallback, model.HISTORY)
        super().__init__(actor, reference, features.labels, local)

    def contradiction(self, _state, _command, outcome):
        return not self.local and not outcome.done and not self.observed(outcome.observation)


def executable(candidate):
    actor = candidate.base
    if not isinstance(actor, Candidate):
        return ORIGINAL_EXECUTABLE(candidate)
    model_actor = actor.actor
    payload = (tuple(model_actor.features.labels), tuple(map(tuple, model_actor.weights.tolist())),
               model_actor.commands, actor.local)
    return (((live.TAG, MODE, payload), ()),)


def restore(underlying, reference, horizon, rules, *, evidence=False):
    tag, variant, detail = rules[0][0]
    if tag != live.TAG or variant != MODE:
        return ORIGINAL_RESTORE(underlying, reference, horizon, rules, evidence=evidence)
    labels, weights, commands, local = detail
    public = model.PublicFeatures({label: index for index, label in enumerate(labels)})
    return live.DeadlineController(Candidate(public, np.asarray(weights), commands, reference, local))


class Attempt(portfolio.Attempt):
    def __init__(self, lags, *, local):
        super().__init__(lags)
        self.local = local

    def propose(self, trials, reference, commands, seed):
        make_bank, assess = proposals.propose, trials.sample
        candidates = history = original = replacement = None
        prior = len(self.events)

        def remember(data, allowed, baseline, horizon, floor, stream):
            nonlocal candidates, history
            candidates, structure = make_bank(data, allowed, baseline, horizon, floor, stream)
            history = data
            return candidates, structure

        def screen(actor, stage):
            nonlocal original, replacement
            if stage == SCREEN and replacement is None and candidates and not any(
                    name.startswith('group_') for name in candidates):
                original = candidates['fresh']
                public, weights = verified_guard.prior.capacity(
                    history, commands, None, None, trials.span-1, verified_guard.prior.WIDER, labels=False)
                replacement = live.DeadlineController(Candidate(public, weights, commands, reference, self.local))
                candidates['fresh'] = replacement
            return assess(replacement if replacement is not None and actor is original else actor, stage)

        with patch.object(proposals, 'propose', remember), patch.object(trials, 'sample', screen):
            rules, status = super().propose(trials, reference, commands, seed)
        if len(self.events) > prior:
            selected = bool(rules and rules[0][0][1] == MODE)
            self.events[-1].update(wider_offer=replacement is not None, wider_nomination=selected)
        return rules, status


def collect(identity, arm, namespace=NAMESPACE):
    if arm == CONTROL:
        return portfolio.collect(panel, identity, arm, namespace=namespace)
    with patch.multiple(portfolio, executable=executable, restore=restore):
        return portfolio.collect(panel, identity, arm, method=partial(Attempt, local=arm == LOCAL), namespace=namespace)


def evaluate(case):
    family, law, draw = case
    shared, output = None, []
    for arm in ARMS:
        header, trace = collect(case, arm)
        if shared is not None and shared != header:
            raise ValueError('all offers need the same concealed edit, clocks and safety scope')
        shared = header
        row = dict(family=family, law=law, draw=draw, arm=arm, refused=bool(trace.get('refused')), spent=trace['spent'])
        if not row['refused']:
            events = trace['binding_events']
            selected = {event['start'] for event in events if event.get('wider_nomination')}
            approved = [trial for trial in trace['trials'] if trial['start'] in selected and trial['approval']]
            row.update(**{phase: score['gain'] for phase, score in trace['scores'].items()},
                       wider_offers=sum(bool(event.get('wider_offer')) for event in events),
                       wider_nominations=len(selected), wider_approvals=len(approved),
                       wider_repair_approvals=sum(trial['start'] >= header['switch'] for trial in approved),
                       final_active=trace['scores']['final']['active'], operating_raw=trace['any_raw_loss'],
                       paid=trace['paid_loss'], scope=trace['scope_failure'], exposed=trace['exposed'])
        output.append(row)
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    draws = PILOT[:1] if args.smoke else PILOT
    roster = ((family, law, draw) for (family, law), draw in product(CASES, draws))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for group in pool.map(evaluate, roster) for row in group])
