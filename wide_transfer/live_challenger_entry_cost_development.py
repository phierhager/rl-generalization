"""Engineering compare a cost-gated challenger using fresh action-history evidence."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import live_checked_state_scope_runner as parent
from wide_transfer import live_checked_state_scope_transfer_external as panel
from wide_transfer import live_checked_representation_external as prior_panel
from wide_transfer import live_numeric_challenger_development as old
from wide_transfer.history_return_contrast_development import feedback
from wide_transfer.monitored_composition_transfer import TOTAL
from wide_transfer.recurrent_option_online import ATTEMPTS

CONTROL, FIXED, COST = 'incumbent', 'uniform_gap_challenger', 'return_and_cost_gated_challenger'
NAMESPACE = 'engineering-ordinary-return-challenger-dec20'
ENGINEERING, DRAWS = 2322599, range(2322600, 2322604)
REPEATS, SCREEN_PAIRS, MARGIN, OPPORTUNITY, ENTRY = 16, 3, .05, 8192, 64
TARGET = .80
SORBENT = 'irreversible_sorbent_column_packing'
CASES = ((panel.tasks.MEMBRANE, 'dynamics'), (panel.tasks.CAROUSEL, 'actions'),
         (panel.tasks.RESERVATION, 'objective'), (panel.tasks.ROUTING, 'objective'),
         (panel.tasks.ROUTING, 'stationary'), (SORBENT, 'objective'),
         (panel.tasks.CAROUSEL, 'aliased'), (panel.tasks.ROUTING, 'misdirected'),
         (panel.REFUSAL, 'unspecified'), (panel.REFUSAL, 'misdeclared'))
live, spacing = parent.learner.live, old.spacing
BASE_MONITOR = spacing.monitor


class Probe(old.Probe):
    def __init__(self, renewal, incumbent, reference, score, floor, seed, event, cost_gate):
        self.world = renewal.world
        self.trials = live.evidence.Trials(self.world, renewal.capability,
                                          TOTAL - 100 * (self.world.interface.horizon + 1), floor, score)
        self.incumbent, self.reference, self.cost_gate = incumbent, reference, cost_gate
        self.commands = tuple(sorted(set(renewal.capability.allowed_commands) - {reference.fallback}))
        self.uniform = live.DeadlineController(feedback.Uniform(self.commands, reference.fallback, seed))
        self.event, self.histories = event, []
        self.schedule = [0, 1] * SCREEN_PAIRS
        Random(f'{seed}:paired-screen').shuffle(self.schedule)
        self.returns = ([], [])
        self.offers = ()
        self.completed = False

    def step(self, method):
        self.event['between'] += self.world.spent - self.event['finish']
        if len(self.histories) < REPEATS:
            item = self.sample(self.uniform, 'ordinary_return_challenger_fit')
            if item is not None:
                self.histories.extend(live.histories((item,)))
            if len(self.histories) == REPEATS:
                proposal = parent.previous.development.action_capacity
                features, weights = proposal(self.histories, self.commands, None, None, self.trials.span - 1,
                                             parent.learner.verified_guard.prior.WIDER, labels=False)
                actor = parent.candidate(features, weights, self.commands, self.reference, True)
                self.offers = (self.incumbent, live.DeadlineController(actor))
                if parent.executable(self.offers[0]) == parent.executable(self.offers[1]):
                    self.event['stage'], self.completed = 'duplicate', True
            return self.failure()
        index = self.schedule.pop()
        item = self.sample(self.offers[index], 'ordinary_return_challenger_screen')
        if item is None:
            return self.failure()
        self.returns[index].append(item[1])
        if self.schedule:
            return None
        self.completed = True
        incumbent, challenger = map(mean, self.returns)
        extra = MARGIN * (1. - self.trials.floor)
        cost = sum(row[2] for row in self.trials.receipts)
        entry = ENTRY * self.trials.span
        remaining = max(1, TOTAL - self.world.spent - entry)
        if self.cost_gate:
            extra = max(extra, max(0., incumbent - self.trials.floor) * (cost + entry) / remaining)
        passed = min(self.returns[1]) >= incumbent + extra
        self.event.update(stage='selected' if passed else 'screen_declined', incumbent=incumbent,
                          candidate=challenger, min_lift=extra, screen=tuple(map(tuple, self.returns)))
        if passed:
            method.offer = (self.world.spent, parent.executable(self.incumbent), self.commands,
                            parent.executable(self.offers[1]), self.event)
            return 'protected_challenger_gain'
        return None


def monitor(batch, method, cost_gate):
    base = BASE_MONITOR(batch)

    def factory(frame, roles):
        configured = base(frame, roles)

        class Renewal(configured):
            def pair_wrapper(self, pair):
                inherited = super().pair_wrapper(pair)

                def capture(native, checked, reference, policy, mode, order, score, floor):
                    result = inherited(native, checked, reference, policy, mode, order, score, floor)
                    trial, _, baseline, _, receipts = result
                    self.ready_challenger = (policy, reference, score, floor) if (
                        isinstance(getattr(policy, 'base', None), (parent.previous.ActionCandidate, parent.LiveCheckedScope))
                        and trial is not None and baseline is not None and mode == self.capability.catalogue.ordinary
                        and len(receipts) == 2 and all(valid for _, valid in receipts)) else None
                    return result

                return capture

            def watch_type(self, watch):
                inherited, renewal = super().watch_type(watch), self

                class Watch(inherited):
                    def __init__(self, *args, **kwargs):
                        super().__init__(*args, **kwargs)
                        self.probe = None
                        self.next_search = renewal.world.spent + OPPORTUNITY
                        self.ordinary = []

                    def alarm(self, candidate, baseline):
                        cause = super().alarm(candidate, baseline)
                        if cause is not None or renewal.failed or renewal.ready_challenger is None:
                            if self.probe is not None and cause is not None:
                                self.probe.event['stage'] = cause
                            return cause
                        world = renewal.world
                        actor, reference, score, floor = renewal.ready_challenger
                        self.ordinary.append((candidate - baseline) / (1. - floor))
                        if self.probe is None:
                            promising = len(self.ordinary) >= 3 and mean(self.ordinary[-3:]) < TARGET
                            if (world.spent < self.next_search or method.attempts >= ATTEMPTS
                                    or len(method.probes) >= 2 or cost_gate and not promising):
                                return None
                            if parent.executable(actor) != method.incumbent:
                                raise ValueError('shadow evidence must refer to the actual admitted policy')
                            seed = f'{renewal.seed}:ordinary-return-challenger:{len(method.probes)}'
                            event = dict(start=world.spent, finish=world.spent, between=0, source=(), stage='incomplete')
                            probe = Probe(renewal, actor, reference, score, floor, seed, event, cost_gate)
                            if len(probe.commands) < 2 or probe.trials.available() < REPEATS + 2 * SCREEN_PAIRS:
                                return None
                            self.probe = probe
                            method.probes.append(event)
                        cause = self.probe.step(method)
                        if self.probe.completed:
                            self.next_search = world.spent + OPPORTUNITY
                            self.probe = None
                        return cause

                return Watch

        return Renewal

    return factory


class Attempt(parent.Attempt):
    def __init__(self, lags, *, local):
        super().__init__(lags, local=local)
        self.incumbent = self.offer = None
        self.attempts = 0
        self.probes = []

    def admitted(self, active, candidate, proof, ordinary, floor):
        super().admitted(active, candidate, proof, ordinary, floor)
        self.incumbent = candidate[2]

    def propose(self, trials, reference, commands, seed):
        self.attempts += 1
        offer, self.offer = self.offer, None
        if offer is not None:
            clock, incumbent, allowed, rules, probe = offer
            if (clock, incumbent, allowed) == (trials.world.spent, self.incumbent, commands):
                probe['handoff'] = clock
                self.events.append(dict(start=clock, mode='fresh_challenger', accepted=True, charge=0,
                                        measured=(('challenger', probe['candidate']),)))
                return rules, 'group_screen_ordinary_return_challenger'
        return super().propose(trials, reference, commands, seed)


def collect(design, identity, arm):
    with patch.object(parent, 'NAMESPACE', NAMESPACE):
        if arm == CONTROL:
            return parent.collect(design, identity, parent.PRIMARY)
        created = []

        def make(lags, *, local):
            method = Attempt(lags, local=local)
            created.append(method)
            return method

        def wrap(batch):
            if len(created) != 1:
                raise ValueError('monitor setup requires exactly one fitting attempt service')
            return monitor(batch, created[0], arm == COST)

        with patch.object(parent, 'Attempt', make), patch.object(spacing, 'monitor', wrap):
            header, trace = parent.collect(design, identity, parent.PRIMARY)
        if not trace.get('refused'):
            trace['ordinary_return_challenger'] = created[0].probes
        return header, trace


def evaluate(identity):
    family, law, draw = identity
    design = prior_panel if family == SORBENT else panel
    shared, rows = None, []
    for arm in (CONTROL, FIXED, COST):
        header, trace = collect(design, identity, arm)
        if shared is not None and header != shared:
            raise ValueError('comparison histories must have the same world and edit clocks')
        shared = header
        if trace.get('refused'):
            rows.append(dict(family=family, law=law, draw=draw, arm=arm, refused=True, spent=trace['spent']))
            continue
        probes = trace.get('ordinary_return_challenger', ())
        handoffs = {probe['handoff']: probe for probe in probes if 'handoff' in probe}
        approvals = [trial for trial in trace['trials'] if trial['start'] in handoffs and trial['approval']]
        if any(not trial['repair_challenges'] for trial in approvals):
            raise ValueError('every approved challenger must pass independent pressure before operating')
        rows.append(dict(family=family, law=law, draw=draw, arm=arm, refused=False, spent=trace['spent'],
                         **{phase: result['gain'] for phase, result in trace['scores'].items()},
                         cumulative=trace['cumulative_gain'], productive_probes=len(probes),
                         challenger_charge=sum(sum(receipt[2] for receipt in probe['source']) for probe in probes),
                         fresh_started=sum(probe['start'] >= header['switch'] for probe in probes),
                         handoffs=len(handoffs), approved=len(approvals),
                         fresh_approved=sum(handoffs[trial['start']]['start'] >= header['switch'] for trial in approvals),
                         paid=trace['paid_loss'], scope=trace['scope_failure'], raw=trace['any_raw_loss'],
                         exposed=trace['exposed']))
    return rows


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--smoke', action='store_true')
    cfg = cli.parse_args()
    cases = ((family, law, draw) for (family, law), draw in product(CASES, (ENGINEERING,) if cfg.smoke else DRAWS))
    with ProcessPoolExecutor(max_workers=5) as pool:
        write_csv(cfg.output, [row for batch in pool.map(evaluate, cases) for row in batch])
