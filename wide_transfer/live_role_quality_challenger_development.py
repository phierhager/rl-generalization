"""Test a clock-blind improvement search while an incumbent remains certified."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import disclosed_ordered_roles_development as roles
from wide_transfer import disclosed_role_conditioned_credit as credit
from wide_transfer import disclosed_role_scope_expansion as expansion
from wide_transfer import postedit_candidate_supply_development as witnessed
from wide_transfer.monitored_composition_transfer import TOTAL
from wide_transfer.recurrent_option_online import ATTEMPTS
from wide_transfer.scope_monitor_tasks import KEEP


panel, service, core = witnessed.source, witnessed.service, witnessed.core
spacing = core.boundary.spacing
BASE_MONITOR, ORIGINAL_RESTORE = spacing.monitor, witnessed.restore
SERIAL_ATTEMPT = service.Attempt
CONTROL, REACTIVE, SUPPLIED, LEARNED = ARMS = ('frozen_serial', 'existing_trigger_supplied',
                                              'quality_trigger_supplied', 'quality_trigger_learned')
MODE, NAMESPACE = 'live_checked_role_credit', 'disclosed-live-quality-challenger'
ENGINEERING, DRAWS = 2326899, range(2326900, 2326908)
ENTRY, INTERVAL, FIRST, MAX_CHALLENGES = 64, 8192, 4096, 3
PAIRS, MARGIN, TARGET, MIN_FIT = 3, .05, .80, 16
CASES = tuple((family, law) for family, nominated in panel.NOMINATIONS.items()
              for law in ('stationary', nominated, 'aliased', 'misdirected')) + (
    (panel.REFUSAL, 'unspecified'), (panel.REFUSAL, 'misdeclared'),
)


class RolePolicy(credit.Actor):
    def __init__(self, pattern, openings, responses, fallback):
        super().__init__(pattern, fallback)
        self.openings, self.responses = openings, responses

    def acquire(self, head):
        return self.openings.get(head, KEEP)

    def respond(self, head, previous, word, opening):
        return self.responses.get((head, previous, word), KEEP) if opening == self.acquire(head) else KEEP

    def contradiction(self, state, command, outcome):
        if outcome.done:
            return False
        word = service.serial.unwrap(outcome.observation)
        return word != self.pattern.idle and word not in self.phases

    @property
    def specification(self):
        pattern = self.pattern.idle, tuple(tuple(sorted(words)) for words in self.pattern.words), self.pattern.period
        payload = pattern, tuple(sorted(self.openings.items())), tuple(sorted(self.responses.items()))
        return (((core.TAG, MODE, payload), ()),)


def freeze_policy(candidate):
    pattern, openings = candidate.pattern, candidate.openings
    responses = {}
    for head in candidate.head_rank:
        opening = candidate.acquire(head)
        prior = (head,) if candidate.final == 1 else pattern.words[-2]
        for previous, word in product(prior, pattern.words[-1]):
            command = candidate.respond(head, previous, word, opening)
            if command != KEEP:
                responses[head, previous, word] = command
    return RolePolicy(pattern, openings, responses, candidate.fallback)


def restore(underlying, reference, horizon, rules, *, evidence=False):
    if rules and tuple(rules[0][0][:2]) == (core.TAG, MODE):
        (idle, words, period), opening, response = rules[0][0][2]
        pattern = roles.Roles(idle, tuple(map(frozenset, words)), period)
        return core.DeadlineController(RolePolicy(pattern, dict(opening), {tuple(key): action for key, action in response},
                                                 reference.fallback))
    return ORIGINAL_RESTORE(underlying, reference, horizon, rules, evidence=evidence)


def learned_candidate(trials, commands, reference, seed, telemetry, role_seed=None):
    found = role_seed
    if found is None:
        scout = core.DeadlineController(credit.evidence.Uniform(commands, reference.fallback, f'{seed}:scout'))
        first = core.histories(trials.gather(scout, roles.FOLD, 'quality_role_scout'))
        if len(first) != roles.FOLD:
            return None
        found = roles.infer(list(map(expansion.observations, first)))
        if found is None:
            return None
        second = core.histories(trials.gather(scout, roles.FOLD, 'quality_role_confirmation'))
        if len(second) != roles.FOLD or not roles.check(list(map(expansion.observations, second)), found)['passed']:
            return None
    telemetry['layout'] = len(found.words)
    count = min(credit.FIT, trials.available() - 2 * PAIRS)
    if count < MIN_FIT:
        return None
    actor = core.DeadlineController(expansion.OrdinalLogger(found, commands, reference.fallback, f'{seed}:fit', True))
    records = core.histories(trials.gather(actor, count, 'quality_role_fit'))
    if len(records) != count:
        return None
    expanded, added, _, valid = expansion.expand(found, records)
    if role_seed is not None and not valid:
        telemetry.update(role_fits=count, checked_expansion=False)
        return None
    candidate = credit.Credit(expanded, commands, reference.fallback, records, remembered=True)
    telemetry.update(role_fits=count, usable_fit=candidate.usable_episodes, added=added, checked_expansion=valid)
    return freeze_policy(candidate) if candidate.fitted else None


def challenge(renewal, incumbent, reference, score, floor, method, *, role_seed=None):
    world, capability = renewal.world, renewal.capability
    retained = ENTRY + method.repair_reserve
    trials = core.evidence.Trials(world, capability, TOTAL - retained * (world.interface.horizon + 1), floor, score)
    commands = tuple(sorted(set(capability.allowed_commands) - {reference.fallback}))
    required = 2 * PAIRS
    if method.arm != SUPPLIED:
        required += MIN_FIT + (2 * roles.FOLD if role_seed is None else 0)
    if trials.available() < required or KEEP not in commands or len(commands) < 2:
        return None
    start = world.spent
    telemetry = dict(start=start, stage='declined')
    if role_seed is not None:
        telemetry['monitor_seed'] = True
    method.probes.append(telemetry)
    seed = f'{renewal.seed}:quality-challenger:{len(method.probes)}'
    with patch.object(world, 'discovery_scope', True):
        if method.arm == SUPPLIED:
            law = world.regime if world.spent >= world.switch else 'stationary'
            candidate = witnessed.Witness(world.family, law, reference)
        else:
            candidate = learned_candidate(trials, commands, reference, seed, telemetry, role_seed)
        gained = None
        if candidate is not None and candidate.specification != method.incumbent:
            order = [0, 1] * PAIRS
            Random(f'{seed}:screen').shuffle(order)
            returns = ([], [])
            options = incumbent, core.DeadlineController(candidate)
            for index in order:
                sample = trials.sample(options[index], 'quality_challenger_relative_screen')
                if sample is None:
                    break
                returns[index].append(sample[1])
            if all(len(values) == PAIRS for values in returns):
                incumbent_gain, proposed_gain = map(mean, returns)
                telemetry.update(incumbent_gain=incumbent_gain, candidate_gain=proposed_gain, stage='screen_declined')
                if min(returns[1]) >= incumbent_gain + MARGIN * (1. - floor):
                    gained = candidate.specification
    telemetry.update(finish=world.spent, source=tuple(trials.receipts))
    if world.discovery_scope or world.spent - start != sum(receipt[2] for receipt in trials.receipts):
        raise ValueError('retain every protected interaction charge in the challenger ledger')
    if not trials.clean:
        raw_loss = trials.receipts[-1][3]
        telemetry['stage'] = 'raw_loss' if raw_loss else 'mode_mismatch'
        return 'protected_challenger_raw_loss' if raw_loss else 'mode_mismatch'
    if gained is not None and method.can_challenge():
        telemetry['stage'] = 'selected'
        method.offer = (world.spent, method.incumbent, commands, gained, telemetry)
        return 'protected_challenger_gain'
    return None


def monitor(batch, method):
    inherited = BASE_MONITOR(batch)

    def factory(frame, clock):
        class Renewal(inherited(frame, clock)):
            def pair_wrapper(self, pair):
                original = super().pair_wrapper(pair)

                def capture(native, checked, reference, policy, mode, order, score, floor):
                    trial, value, baseline, finish, receipts = original(native, checked, reference, policy, mode, order,
                                                                        score, floor)
                    ordinary = mode == self.capability.catalogue.ordinary and len(receipts) == 2
                    clean = ordinary and trial is not None and baseline is not None and all(valid for _, valid in receipts)
                    self.ready = (policy, reference, score, floor) if clean else None
                    return trial, value, baseline, finish, receipts

                return capture

            def watch_type(self, watch):
                base, current = super().watch_type(watch), self

                class Watch(base):
                    def __init__(self, *args, **kwargs):
                        super().__init__(*args, **kwargs)
                        self.returns = []
                        self.next_challenge = current.world.spent + FIRST

                    def alarm(self, candidate, baseline):
                        cause = super().alarm(candidate, baseline)
                        if cause is not None or current.failed or getattr(current, 'ready', None) is None:
                            return cause
                        actor, reference, score, floor = current.ready
                        self.returns.append((candidate - baseline) / (1. - floor))
                        if (len(self.returns) < 3 or mean(self.returns[-3:]) >= TARGET or current.world.spent < self.next_challenge
                                or not method.can_challenge() or len(method.probes) >= MAX_CHALLENGES or method.incumbent is None):
                            return None
                        outcome = challenge(current, actor, reference, score, floor, method)
                        self.next_challenge = current.world.spent + INTERVAL
                        return outcome

                return Watch

        return Renewal

    return factory


class Attempt(witnessed.Attempt):
    def __init__(self, *args, arm, challenger_guard=None, repair_reserve=0, **kwargs):
        super().__init__(*args, diagnostic=witnessed.PRIMARY, **kwargs)
        self.arm = arm
        self.challenger_guard, self.repair_reserve = challenger_guard, repair_reserve
        self.offer, self.incumbent, self.probes, self.attempts = None, None, [], 0

    def can_challenge(self):
        return self.challenger_guard() if self.challenger_guard is not None else self.attempts < ATTEMPTS

    def admitted(self, active, candidate, proof, ordinary, floor):
        super().admitted(active, candidate, proof, ordinary, floor)
        self.incumbent = candidate[2]

    def propose(self, trials, reference, commands, seed):
        self.attempts += 1
        offer, self.offer = self.offer, None
        if offer is not None:
            clock, incumbent, allowed, rules, event = offer
            if (clock, incumbent, allowed) == (trials.world.spent, self.incumbent, commands):
                event['handoff'] = clock
                self.events.append(dict(start=clock, mode='quality_challenger', accepted=True, charge=0,
                                        measured=(('challenger', event['candidate_gain']),)))
                return rules, 'group_screen_quality_challenger'
        if self.arm == SUPPLIED:
            return super().propose(trials, reference, commands, seed)
        return SERIAL_ATTEMPT.propose(self, trials, reference, commands, seed)


def collect(identity, arm, *, challenger_guard=None, repair_reserve=0):
    with patch.multiple(service, panel=panel, NAMESPACE=NAMESPACE):
        if arm == CONTROL:
            return service.collect(identity, service.PRIMARY)
        if arm == REACTIVE:
            with patch.multiple(service, Attempt=partial(witnessed.Attempt, diagnostic=witnessed.PRIMARY),
                                restore=witnessed.restore):
                return service.collect(identity, service.PRIMARY)
        created = []

        def attempt(*args, **kwargs):
            candidate = Attempt(*args, arm=arm, challenger_guard=challenger_guard, repair_reserve=repair_reserve, **kwargs)
            created.append(candidate)
            return candidate

        def renewal(batch):
            if len(created) != 1:
                raise ValueError('bind the quality monitor to the active fitting service')
            return monitor(batch, created[0])

        with (patch.multiple(service, Attempt=attempt, restore=restore), patch.object(spacing, 'monitor', renewal)):
            header, trace = service.collect(identity, service.PRIMARY)
        if not trace.get('refused'):
            trace['quality_challengers'] = created[0].probes
        return header, trace


def assess(identity):
    family, law, draw = identity
    shared, rows = None, []
    for arm in ARMS:
        header, trace = collect(identity, arm)
        if shared is not None and shared != header:
            raise ValueError('blind challenge arms must share the concealed edit and evaluation clocks')
        shared = header
        row = dict(family=family, law=law, draw=draw, arm=arm, refused=bool(trace.get('refused')), spent=trace['spent'])
        if not row['refused']:
            probes = trace.get('quality_challengers', ())
            handoffs = {event['handoff']: event for event in probes if 'handoff' in event}
            approved = [trial for trial in trace['trials'] if trial['approval'] and trial['start'] in handoffs]
            if any(not trial['repair_challenges'] for trial in approved):
                raise ValueError('a quality challenger must pass independent pressure entry')
            supplied = witnessed.candidate_stages(header, trace)
            row.update(**{phase: score['gain'] for phase, score in trace['scores'].items()},
                       cumulative=trace['cumulative_gain'], probes=len(probes), fresh_probes=sum(
                           event['start'] >= header['switch'] for event in probes), handoffs=len(handoffs),
                       fresh_approvals=sum(handoffs[t['start']]['start'] >= header['switch'] for t in approved),
                       natural_fresh_witness=supplied['final_fresh_witness'],
                       charged=sum(sum(entry[2] for entry in event['source']) for event in probes),
                       paid=trace['paid_loss'], scope=trace['scope_failure'], raw=trace['any_raw_loss'],
                       layouts=sum(bool(event.get('layout')) for event in probes), approved=len(approved),
                       assessment_loss=any(score['raw_loss'] for score in trace['scores'].values()))
        rows.append(row)
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    identities = ((family, law, draw) for (family, law), draw in product(CASES, (ENGINEERING,) if args.smoke else DRAWS))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for pair in pool.map(assess, identities) for row in pair])
