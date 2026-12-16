"""Test protected challengers while the independently admitted incumbent operates."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import live_ordinary_readout_credit_development as base
from wide_transfer import protected_numeric_challenger_development as development
from wide_transfer.history_return_contrast_development import feedback
from wide_transfer.monitored_composition_transfer import TOTAL
from wide_transfer.recurrent_option_online import ATTEMPTS

INCUMBENT, CHALLENGER = base.FACTORED, 'live_checked_numeric_challenger'
NAMESPACE = 'engineering-live-numeric-challenger'
DRAWS = range(2306160, 2306176)
ADVERSE = 'aliased', 'misdirected'
CASES = (*development.CASES, *product((development.FROST, development.DELTA, development.disclosed.REFUSAL), ADVERSE))
GAP, FIT, MAX_PROBES = 8192, 16, 3
live, service = base.live, base.service
spacing = live.boundary.spacing
BASE_MONITOR = spacing.monitor


class Probe:
    def __init__(self, renewal, incumbent, score, floor, seed, event):
        self.world = renewal.world
        self.trials = live.evidence.Trials(self.world, renewal.capability,
                                          TOTAL - 100 * (self.world.interface.horizon + 1), floor, score)
        self.incumbent = incumbent
        self.commands = incumbent.base.commands
        self.uniform = live.DeadlineController(feedback.Uniform(self.commands, incumbent.base.fallback, seed))
        self.event = event
        self.histories = []
        self.schedule = list(range(3)) * (development.SCREEN // 3)
        Random(f'{seed}:screen').shuffle(self.schedule)
        self.returns = ([], [], [])
        self.offers = ()
        self.completed = False

    def sample(self, actor, stage):
        with patch.object(self.world, 'discovery_scope', True):
            item = self.trials.sample(actor, stage)
        self.event.update(finish=self.world.spent, source=tuple(self.trials.receipts))
        if self.world.discovery_scope or self.world.spent - self.event['start'] != sum(
                receipt[2] for receipt in self.trials.receipts) + self.event['between']:
            raise ValueError('account for protected challenger resets and intervening service separately')
        if item is None:
            self.completed = True
            self.event['stage'] = 'scope' if not self.trials.clean else 'deadline'
        return item

    def step(self, method):
        self.event['between'] += self.world.spent - self.event['finish']
        if len(self.histories) < FIT:
            item = self.sample(self.uniform, 'numeric_challenger_scout')
            if item is not None:
                self.histories.extend(live.histories((item,)))
            if len(self.histories) == FIT:
                incumbent = self.incumbent.base
                cold, anchored, aligned = development.challenger(
                    self.histories, incumbent, self.commands, incumbent.fallback, self.trials.span - 1)
                self.offers = (self.incumbent, live.DeadlineController(cold), live.DeadlineController(anchored))
                self.event['aligned'] = aligned
                if cold is incumbent:
                    self.event['stage'], self.completed = 'unidentified', True
            return self.failure()
        arm = self.schedule.pop()
        item = self.sample(self.offers[arm], 'numeric_challenger_relative_screen')
        if item is None:
            return self.failure()
        self.returns[arm].append(item[1])
        if self.schedule:
            return None
        self.completed = True
        incumbent = base.executable(self.incumbent)
        threshold = mean(self.returns[0]) + development.MARGIN * (1. - self.trials.floor)
        promising = [index for index in (1, 2) if min(self.returns[index]) >= threshold
                     and base.executable(self.offers[index]) != incumbent]
        selected = max(promising, key=lambda index: (mean(self.returns[index]), -index), default=0)
        self.event.update(stage=development.ARMS[selected], returns=tuple(map(tuple, self.returns)))
        if selected:
            rules = base.executable(self.offers[selected])
            method.offer = self.world.spent, incumbent, self.commands, rules, self.event
            return 'protected_challenger_gain'
        return None

    def failure(self):
        if self.trials.clean:
            return None
        self.event['stage'] = 'raw_loss' if self.trials.receipts[-1][3] else 'mode_mismatch'
        return ('protected_challenger_raw_loss' if self.event['stage'] == 'raw_loss' else 'mode_mismatch')


def monitor(batch, method):
    parent = BASE_MONITOR(batch)

    def factory(frame, roles):
        class Renewal(parent(frame, roles)):
            def pair_wrapper(self, pair):
                inherited = super().pair_wrapper(pair)

                def capture(native, checked, reference, policy, mode, order, score, floor):
                    result = inherited(native, checked, reference, policy, mode, order, score, floor)
                    trial, _, baseline, _, receipts = result
                    self.shadow_incumbent = (policy, score, floor) if (
                        isinstance(getattr(policy, 'base', None), base.Policy) and trial is not None
                        and mode == self.capability.catalogue.ordinary and baseline is not None
                        and len(receipts) == 2 and all(valid for _, valid in receipts)) else None
                    return result

                return capture

            def watch_type(self, watch):
                inherited, renewal = super().watch_type(watch), self

                class Watch(inherited):
                    def __init__(self, *args, **kwargs):
                        super().__init__(*args, **kwargs)
                        self.shadow = None
                        self.next_shadow = renewal.world.spent + GAP

                    def alarm(self, candidate, baseline):
                        cause = super().alarm(candidate, baseline)
                        if cause is not None or renewal.failed or renewal.shadow_incumbent is None:
                            if self.shadow is not None and cause is not None:
                                self.shadow.event['stage'] = cause
                            return cause
                        world = renewal.world
                        if self.shadow is None:
                            if (world.spent < self.next_shadow or method.attempts >= ATTEMPTS
                                    or len(method.probes) >= MAX_PROBES):
                                return None
                            actor, score, floor = renewal.shadow_incumbent
                            if base.executable(actor) != method.admitted_rules:
                                raise ValueError('a challenger requires the exact admitted incumbent')
                            seed = f'{renewal.seed}:active-numeric-challenger:{len(method.probes)}'
                            event = dict(start=world.spent, finish=world.spent, between=0, source=(), stage='incomplete')
                            probe = Probe(renewal, actor, score, floor, seed, event)
                            if probe.trials.available() < FIT + development.SCREEN:
                                return None
                            self.shadow = probe
                            method.probes.append(event)
                        cause = self.shadow.step(method)
                        if self.shadow.completed:
                            self.next_shadow = world.spent + GAP
                            self.shadow = None
                        return cause

                return Watch

        return Renewal

    return factory


class Attempt(base.Attempt):
    def __init__(self):
        super().__init__()
        self.admitted_rules = None
        self.attempts = 0
        self.offer = None
        self.probes = []

    def admitted(self, learner, candidate, proof, ordinary, floor):
        super().admitted(learner, candidate, proof, ordinary, floor)
        self.admitted_rules = candidate[2]

    def propose(self, trials, reference, commands, seed):
        offer, self.offer = self.offer, None
        if offer is None:
            return super().propose(trials, reference, commands, seed)
        clock, incumbent, allowed, rules, probe = offer
        if clock != trials.world.spent or self.admitted_rules != incumbent or commands != allowed:
            return super().propose(trials, reference, commands, seed)
        probe['handoff'] = clock
        chosen = development.ARMS.index(probe['stage'])
        self.events.append(dict(start=clock, mode=base.NAME, accepted=True, charge=0, numeric_screen=True,
                                numeric_nomination=True, challenger=True,
                                measured=((probe['stage'], mean(probe['returns'][chosen])),)))
        return rules, 'group_screen_numeric_challenger'

    def fit(self, *args, **kwargs):
        self.attempts += 1
        return service.checked_fit(*args, **kwargs)


def collect(panel, identity, arm, namespace=NAMESPACE):
    if arm == INCUMBENT:
        return base.collect(panel, identity, base.FACTORED, namespace)
    method = Attempt()
    with (patch.object(service.frame.parents, 'restore', base.restore), patch.object(live, 'fit', method.fit),
          patch.object(spacing, 'monitor', lambda batch: monitor(batch, method))):
        header, trace = service.frame.parents.collect(panel, identity, arm, method=method, namespace=namespace)
    if not trace.get('refused'):
        trace.update(recipe_excitation=method.excitation, challenger_probes=method.probes)
    return header, trace


def evaluate(identity):
    panel = development.disclosed
    header, before = collect(panel, identity, INCUMBENT)
    matched, after = collect(panel, identity, CHALLENGER)
    if header != matched:
        raise ValueError('the edit and evaluation clocks must match across the two services')
    result = dict(header, arms={INCUMBENT: before, CHALLENGER: after})
    rows = service.trace_receipts(result)
    for row in rows:
        trace = result['arms'][row['arm']]
        if trace.get('refused'):
            continue
        probes = trace.get('challenger_probes', ())
        handoffs = {probe['handoff']: probe for probe in probes if 'handoff' in probe}
        approvals = [trial for trial in trace['trials'] if trial['start'] in handoffs and trial['approval']]
        if any(not trial['repair_challenges'] or trial['route'] != live.TAG for trial in approvals):
            raise ValueError('every accepted challenger requires independent pressure and full entry')
        switch = header['switch']
        post = [trial for trial in approvals if trial['start'] >= switch]
        completed = [probe for probe in probes if len(probe['source']) == FIT + development.SCREEN]
        row.update(probes=len(probes), protected_resets=sum(len(probe['source']) for probe in probes),
                   challenger_charge=sum(receipt[2] for probe in probes for receipt in probe['source']),
                   challenged_raw=sum(probe['stage'] == 'raw_loss' for probe in probes),
                   invalid_receipt=sum(probe['stage'] == 'mode_mismatch' for probe in probes),
                   fully_postedit_screen=sum(probe['start'] >= switch for probe in completed),
                   crosses_edit=sum(probe['start'] < switch < probe['finish'] for probe in completed),
                   handoffs=len(handoffs), checked_approvals=len(approvals), checked_postedit=len(post),
                   checked_fresh_source=sum(handoffs[trial['start']]['start'] >= switch for trial in post),
                   challenger_entry_charge=sum(trial['finish'] - trial['start'] for trial in approvals),
                   postedit_early=sum(trial['finish'] <= header['clocks']['early'] for trial in post),
                   service_checks=len(trace['sequence_renewals']), exposed=trace['exposed'],
                   cumulative=trace['cumulative_gain'])
    return rows


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--workers', type=int, default=4)
    cli.add_argument('--smoke', action='store_true')
    options = cli.parse_args()
    cases = ((family, law, draw) for (family, law), draw in product(CASES, DRAWS[:1] if options.smoke else DRAWS))
    with ProcessPoolExecutor(max_workers=options.workers) as pool:
        write_csv(options.output, [row for group in pool.map(evaluate, cases) for row in group])
