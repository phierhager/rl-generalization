"""Offer terminal-return policies through the inherited protected live service."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from functools import partial
from itertools import product
from pathlib import Path
from statistics import mean
from unittest.mock import patch

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import history_return_contrast_development as model
from wide_transfer import matched_pressure_witness_boundary as boundary
from wide_transfer import observed_dynamics_service as pressure
from wide_transfer.envelope_learner import DeadlineController


INHERITED, CURRENT, HISTORY = ARMS = 'inherited_service', model.CURRENT, model.HISTORY
SCOUT, FIT, SCREEN = 6, model.BUDGETS[0], 6
ALPHABET, MIN_GAIN = 8, .80
TAG, NAMESPACE = 'checked_history_return', 'disclosed-live-return-contrasts'
design, service, evidence = model.design, boundary.service, model.feedback.evidence


class CheckedPolicy(model.HistoryPolicy):
    def action(self, state, remaining, abort=False):
        return super().action(state, remaining, abort or state[0] == self.features.unknown)

    def contradiction(self, _context, _command, outcome):
        return not outcome.done and self.features.word(model.unwrap(outcome.observation)) == self.features.unknown

    def record(self):
        return dict(readings=tuple(self.features.labels), weights=self.weights.tolist(),
                    commands=self.commands, mode=self.mode, fallback=self.fallback)


def restore(underlying, reference, horizon, rules, *, evidence=False):
    tag, mode, payload = rules[0][0]
    if tag != TAG:
        return underlying(reference, horizon, rules, evidence=evidence)
    readings, weights, commands = payload
    features = model.PublicFeatures({word: index for index, word in enumerate(readings)})
    return DeadlineController(CheckedPolicy(features, np.asarray(weights), commands, reference.fallback, mode))


def histories(records):
    return [(*evidence.words_and_commands(episode, include_terminal=True), raw) for episode, raw in records]


def compact(records):
    readings = {word for words, commands, _ in histories(records) for word in words[:len(commands)]}
    return 2 <= len(readings) <= ALPHABET


def nominate(trials, reference, commands, seed, arm, *, exploration=None):
    stream = f'{seed}:return-exploration'
    independent = model.feedback.Uniform(commands, reference.fallback, stream)
    actor = DeadlineController(independent)
    scout = trials.gather(actor, SCOUT, 'history_return_scout')
    if len(scout) != SCOUT or not compact(scout):
        return (), 'scout_declined'
    if exploration is not None:
        assigned = exploration(commands, reference.fallback, stream)
        assigned.random.setstate(independent.random.getstate())
        actor = DeadlineController(assigned)
    rest = trials.gather(actor, FIT - SCOUT, 'history_return_fit')
    if len(rest) != FIT - SCOUT:
        return (), 'incomplete_fit'
    fitted, weights = model.fit_returns(histories(scout + rest), commands, arm, trials.span - 1)
    payload = tuple(fitted.labels), tuple(tuple(map(float, row)) for row in weights), commands
    rules = (((TAG, arm, payload), ()),)
    proposal = restore(None, reference, trials.span - 1, rules)
    tested = trials.gather(proposal, SCREEN, 'history_return_screen')
    if len(tested) == SCREEN and mean(raw for _, raw in tested) >= trials.floor + MIN_GAIN * (1. - trials.floor):
        return rules, 'screen_passed'
    return (), 'screen_declined'


def fit(self, world, reference, capability, deadline, seed, floor, score, *, arm, findings, exploration=None):
    original = boundary.ORIGINAL_FIT
    span = world.interface.horizon + 1
    challenges = (len(capability.catalogue.names) - 1) * pressure.REPAIR_CHALLENGES
    trials = evidence.Trials(world, capability, deadline - challenges * span, floor, score)
    commands = tuple(sorted(set(capability.allowed_commands) - {reference.fallback}))
    if self.renewal.failed or self.renewal.fault_seen or len(commands) < 2 or trials.available() < FIT + SCREEN:
        return original(self, world, reference, capability, deadline, seed, floor, score)

    start = world.spent
    with patch.object(world, 'discovery_scope', True):
        rules, stage = nominate(trials, reference, commands, seed, arm, exploration=exploration)
    charge = world.spent - start
    source = tuple(trials.receipts)
    if charge != sum(item[2] for item in source):
        raise ValueError('account for every protected return fitting interaction')
    findings.append(dict(stage=stage, start=start, charge=charge))
    details = dict(start=start, source=source, fit_charge=charge, route=TAG, history_return=stage)
    if not trials.clean:
        return (), 'mode_mismatch', details
    if rules:
        decline = pressure.repair_challenge(world, reference, capability, deadline, seed, floor, score, details)
        if decline is not None:
            if decline == 'command_pair_pressure_loss':
                self.renewal.fault_seen = True
            findings[-1]['stage'] = decline
            return (), 'mode_mismatch' if decline == 'mode_mismatch' else 'complete', dict(details, route=decline)
        return evidence.proposal(rules), 'complete', dict(details, structured_candidate=TAG)

    options, status, inherited = original(self, world, reference, capability, deadline, seed, floor, score)
    combined = source + tuple(inherited['source'])
    if world.spent - start != sum(item[2] for item in combined):
        raise ValueError('retain the fitted and inherited interaction charges')
    return options, status, dict(inherited, start=start, source=combined, fit_charge=world.spent-start,
                                 history_return=stage)


def collect(panel, identity, arm, namespace, *, exploration=None):
    findings = []
    with ExitStack() as hooks:
        hooks.enter_context(patch.object(service, 'BASE_RENEWAL', boundary.spacing.monitor(1)))
        if arm != INHERITED:
            prior, portfolio = boundary.prior, boundary.portfolio
            hooks.enter_context(patch.multiple(prior, FIT=partial(fit, arm=arm, findings=findings,
                                                                 exploration=exploration),
                                              DECLARED_ROUTES=(*prior.DECLARED_ROUTES, TAG)))
            hooks.enter_context(patch.object(prior, 'restore_local', partial(restore, boundary.LOCAL_RESTORE)))
            hooks.enter_context(patch.object(portfolio, 'base_restore', partial(restore, boundary.PORTFOLIO_RESTORE)))
        row, _ = service.run(panel, identity, namespace, service.FULL)
    trace, = row.pop('arms').values()
    if not trace.get('refused'):
        trace['history_return'] = findings
    return row, trace


def compare(identity, panel=design, namespace=NAMESPACE):
    shared, traces = None, {}
    for arm in ARMS:
        row, traces[arm] = collect(panel, identity, arm, namespace)
        if shared is not None and row != shared:
            raise ValueError('pair the protected services on the same world and edit clocks')
        shared = row
    return dict(shared, arms=traces)


def evaluate(identity):
    row = compare(identity)
    rows = []
    fields = {key: row[key] for key in ('family', 'law', 'draw')}
    for arm, trace in row['arms'].items():
        common = dict(fields, arm=arm, refused=bool(trace.get('refused')), spent=trace['spent'])
        if trace.get('refused'):
            rows.append(common)
            continue
        fits = trace['history_return']
        approved = [trial for trial in trace['trials'] if trial['approval'] and trial['route'] == TAG]
        repair = [trial['finish'] - row['switch'] for trial in approved if trial['start'] >= row['switch']]
        scores = trace['scores']
        rows.append(dict(common, fits=len(fits), additional_charge=sum(fit['charge'] for fit in fits),
                         scouts_declined=sum(fit['stage'] == 'scout_declined' for fit in fits),
                         screens_passed=sum(fit['stage'] == 'screen_passed' for fit in fits),
                         approvals=len(approved), repair=min(repair, default=None), active=scores['final']['active'],
                         early=scores['early']['gain'], sampled=scores['sampled']['gain'], final=scores['final']['gain'],
                         cumulative=trace['cumulative_gain'], exposed=trace['exposed'], raw=trace['any_raw_loss'],
                         paid=trace['paid_loss'], scope=trace['scope_failure']))
    return rows


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--first-draw', type=int, default=2276300)
    cli.add_argument('--draws', type=int, default=16)
    cli.add_argument('--workers', type=int, default=2)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    cases = ((family, law, draw) for family, draw in product(design.FAMILIES,
             range(args.first_draw, args.first_draw + args.draws)) for law in design.regimes(family))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for group in pool.map(evaluate, cases) for row in group])
