"""Offer discovered pair policies through independent live gain and harm evidence."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from pathlib import Path
from statistics import mean
from unittest.mock import patch

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import history_return_live_development as live
from wide_transfer import paired_event_return_development as paired


SHORT, ADDITIVE, JOINT = ARMS = ('compact_history_service', *paired.ARMS[1:])
MODE, NAMESPACE = 'observed_pair_return', 'disclosed-live-paired-events'
PAIR_RESETS, SCREEN_GAIN = 32, .10
panel, history = paired.panel, paired.omission.history
ORIGINAL_NOMINATION, ORIGINAL_RESTORE = live.nominate, live.restore


def vectors(values):
    return tuple(tuple(map(float, row)) for row in values)


def program(policy):
    raw = (policy.roles, tuple(policy.readings), policy.choices, vectors(policy.traces),
           vectors(policy.similarity), tuple(map(float, policy.weights)))
    return (((live.TAG, MODE, raw), ()),)


class StoredPair(paired.PairPolicy):
    def __init__(self, payload, fallback):
        roles, words, choices, traces, similarity, weights = payload
        self.representation, self.fallback, self.roles = self, fallback, tuple(roles)
        self.readings = {word: index for index, word in enumerate(words)}
        self.choices = tuple(map(tuple, choices))
        self.traces, self.weights = np.asarray(traces), np.asarray(weights)
        self.similarity = np.asarray(similarity)
        self.zeros = (0,) * len(words)


def at_role(state, roles):
    reading, phase = state[:2]
    return phase < len(roles) and reading == roles[phase]


class ReferenceRoute:
    guards, table = {}, {}

    def __init__(self, local, reference, use_local):
        self.representation, self.fallback = self, reference.fallback
        self.local, self.reference, self.use_local = local, reference, use_local

    def start(self, observation):
        return self.local.representation.start(observation), self.reference.representation.start(observation)

    def advance(self, context, action, observation):
        local, baseline = context
        return (self.local.representation.advance(local, action, observation),
                self.reference.representation.advance(baseline, action, observation))

    def action(self, context, remaining, abort=False):
        local, baseline = context
        if abort:
            return self.fallback
        if self.use_local(local):
            return self.local.action(local, remaining)
        return self.reference.action(baseline, remaining)


class CheckedPair(ReferenceRoute):
    def record(self):
        return dict(program=program(self.local), fallback=self.fallback)

    def contradiction(self, context, _action, outcome):
        local, _ = context
        current, phase = local[:2]
        first, second = self.local.roles
        following = live.model.unwrap(outcome.observation)
        if outcome.done:
            return phase == 0 or (phase == 1 and current != second)
        return ((phase == 0 and current != first and following == second)
                or (phase == 1 and following == first))


def restore(underlying, reference, horizon, rules, *, evidence=False):
    tag, mode, payload = rules[0][0]
    if (tag, mode) != (live.TAG, MODE):
        return ORIGINAL_RESTORE(underlying, reference, horizon, rules, evidence=evidence)
    local = StoredPair(payload, reference.fallback)
    return live.DeadlineController(CheckedPair(local, reference, partial(at_role, roles=local.roles)))


def nominate(trials, reference, commands, seed, mode, *, exploration=None, arm):
    scouting, gather = [], trials.gather

    def retain(actor, count, label):
        observed = gather(actor, count, label)
        if label == 'history_return_scout':
            scouting.extend(observed)
        return observed

    with patch.object(trials, 'gather', retain):
        old, state = ORIGINAL_NOMINATION(trials, reference, commands, seed, mode, exploration=exploration)
    if state != 'scout_declined' or len(scouting) != live.SCOUT or not trials.clean:
        return old, state
    scout = live.histories(scouting)
    markers = paired.omission.rare_recurrent(scout)[:2]
    roles = paired.paired_events(scout, frozenset(markers))
    check = paired.omission.CHECK
    if roles is None:
        return (), 'pair_no_order'
    if trials.available() < 3 * check + PAIR_RESETS + live.SCREEN:
        return (), 'pair_budget_limited'
    width = 1. - trials.floor
    baseline = live.DeadlineController(exploration(commands, reference.fallback, f'{seed}:pair-ordinary'))
    standard = gather(baseline, check, 'pair_ordinary_check')
    if len(standard) != check:
        return (), 'pair_incomplete'
    level = mean(value for _, value in standard)
    if level < trials.floor + paired.omission.MIN_GAIN * width:
        return (), 'pair_ordinary_declined'
    for index, word in enumerate(roles):
        explored = exploration(commands, reference.fallback, f'{seed}:pair-omission-{index}')
        actor = live.DeadlineController(ReferenceRoute(explored, reference, lambda context: context[0] != word))
        withheld = gather(actor, check, 'pair_omission_check')
        if len(withheld) != check or level - mean(value for _, value in withheld) < paired.omission.MIN_EFFECT * width:
            return (), 'pair_omission_declined'

    assignment = paired.PairLogger(reference.fallback, roles, tuple(product(commands, repeat=2)), PAIR_RESETS, seed)
    trial_actor = live.DeadlineController(ReferenceRoute(assignment, reference, partial(at_role, roles=roles)))
    fitted = gather(trial_actor, PAIR_RESETS, 'protected_pair_fit')
    if len(fitted) != PAIR_RESETS:
        return (), 'pair_incomplete'
    models = paired.fit(live.histories(fitted), roles, reference.fallback)
    if models is None:
        return (), 'pair_unidentified'
    policies, _, _ = models
    rules = program(policies[arm])
    candidate = restore(None, reference, trials.span-1, rules)
    checked = gather(candidate, live.SCREEN, 'protected_pair_screen')
    if len(checked) == live.SCREEN and mean(value for _, value in checked) >= trials.floor + SCREEN_GAIN * width:
        return rules, 'pair_screen_passed'
    return (), 'pair_screen_declined'


def compare(identity, namespace=NAMESPACE):
    shared, traces = None, {}
    explore = history.assignment.Repeated
    for arm in ARMS:
        proposals = {}
        if arm == SHORT:
            header, traces[arm] = live.collect(panel, identity, live.HISTORY, namespace, exploration=explore)
        else:
            def record(trials, *args, **kwargs):
                rules, stage = nominate(trials, *args, **kwargs, arm=arm)
                proposals[trials.start] = stage
                return rules, stage

            with patch.multiple(live, nominate=record, restore=restore):
                header, traces[arm] = live.collect(panel, identity, live.HISTORY, namespace, exploration=explore)
        if not traces[arm].get('refused'):
            traces[arm]['paired_nomination'] = proposals
        if shared is not None and header != shared:
            raise ValueError('retain the same world and arbitrary-time service clocks across arms')
        shared = header
    return dict(shared, arms=traces)


def evaluate(identity):
    family, law, draw = identity
    comparison = compare(identity)
    rows = []
    for arm, trace in comparison['arms'].items():
        base = dict(family=family, law=law, draw=draw, arm=arm, spent=trace['spent'], refused=bool(trace.get('refused')))
        if trace.get('refused'):
            rows.append(base)
            continue
        scores, proposals = trace['scores'], trace['paired_nomination']
        stages = tuple(proposals.values())
        started = {start for start, stage in proposals.items() if stage == 'pair_screen_passed'}
        approved = [trial for trial in trace['trials']
                    if trial['approval'] and trial['route'] == live.TAG and trial['start'] in started]
        repair = [trial['finish'] - comparison['switch'] for trial in approved
                  if trial['start'] >= comparison['switch']]
        challenged = sum(fit['start'] in started and fit['stage'] != 'pair_screen_passed'
                         for fit in trace['history_return'])
        rows.append(dict(base, early=scores['early']['gain'], final=scores['final']['gain'],
                         sampled=scores['sampled']['gain'], cumulative=trace['cumulative_gain'],
                         pair_order_declines=stages.count('pair_no_order'),
                         pair_budget_declines=stages.count('pair_budget_limited'),
                         pair_ordinary_declines=stages.count('pair_ordinary_declined'),
                         pair_omission_declines=stages.count('pair_omission_declined'),
                         pair_unidentified=stages.count('pair_unidentified'),
                         pair_screens=sum(stage.startswith('pair_screen') for stage in stages),
                         pair_nominations=len(started), pair_challenge_declines=challenged,
                         pair_approvals=len(approved), pair_repair=min(repair, default=None),
                         active=scores['final']['active'], exposed=trace['exposed'], scope=trace['scope_failure'],
                         paid=trace['paid_loss'], raw=trace['any_raw_loss'],
                         scored_losses=sum(score['raw_loss'] for score in scores.values())))
    return rows


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--first-draw', type=int, required=True)
    cli.add_argument('--draws', type=int, default=8)
    cli.add_argument('--workers', type=int, default=4)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    panel.authenticate_learner()
    roster = ((family, law, draw) for family, draw in product(panel.FAMILIES, range(args.first_draw, args.first_draw+args.draws))
              for law in panel.regimes(family))
    with ProcessPoolExecutor(max_workers=args.workers) as workers:
        write_csv(args.output, [row for group in workers.map(evaluate, roster) for row in group])
