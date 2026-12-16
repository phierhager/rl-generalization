"""Use metered reference rollouts to propose an earlier observation repair."""

import argparse
import json
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from importlib import import_module
from pathlib import Path
from random import Random
from statistics import mean
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import observation_binding_live_development as active
from wide_transfer import passive_observation_binding_diagnostic as passive


NAMESPACE = 'disclosed-passive-observation-repair'
ARMS = 'separate_repair_fitting', 'reuse_reference_histories'
RETAINED, ADVANTAGE = .80, .05
live, receipts, binding = active.live, passive.receipts, active.binding


class Reuse(active.Attempt):
    def __init__(self):
        super().__init__(active.CHECK)
        self.reference_archive = []
        self.recent = deque(maxlen=passive.RECENT)
        self.reuse_events = []
        self.incumbent = None
        self.anchor = 0.
        self.read_return = receipts.checked_return

    def inspect_return(self, checked, policy, floor, score, candidate):
        trial, raw = self.read_return(checked, policy, floor, score, candidate)
        if self.incumbent and not candidate and policy.valid:
            native = checked.environment.environment
            if native.requested == native.menu.ordinary:
                history, = live.histories(((trial, raw),))
                if len(self.reference_archive) < passive.ARCHIVED:
                    self.reference_archive.append(history)
                self.recent.append(history)
        return trial, raw

    def admitted(self, learner, candidate, proof, ordinary, floor):
        prior = self.archive
        super().admitted(learner, candidate, proof, ordinary, floor)
        rules = candidate[2]
        uses_binding = rules[0][0][:2] == (live.TAG, active.TAG)
        self.incumbent = rules if uses_binding else None
        if self.archive is not prior:
            self.reference_archive.clear()
            self.recent.clear()
            self.anchor = mean(value - floor for mode, value, _, valid in proof['entry_evidence']
                               if mode == ordinary and valid)

    def propose_with_reference(self, trials, reference, commands, seed):
        if (self.incumbent is None or self.archive.commands != commands or trials.available() < binding.SCREEN
                or len(self.reference_archive) != passive.ARCHIVED or len(self.recent) != passive.RECENT):
            return (), 'passive_binding_unavailable'
        start = trials.world.spent
        recent = tuple(self.recent)
        vocabulary, horizon = self.archive.fit[0].labels, trials.span - 1
        matches = [binding.identify(binding.profiles(self.reference_archive[fold::2], commands, horizon, vocabulary),
                                    binding.profiles(recent[fold::2], commands, horizon)) for fold in (0, 1)]
        mapping = {word: archived for word, archived in matches[0].items() if matches[1].get(word) == archived}
        if not any(word != archived for word, archived in mapping.items()):
            return (), 'passive_binding_unresolved'
        proposed = active.rules(self.archive.fit, commands, mapping)
        if proposed == self.incumbent:
            return (), 'passive_binding_unchanged'
        policies = [active.restore(None, reference, horizon, item) for item in (self.incumbent, proposed)]
        order = list(range(len(policies))) * (binding.SCREEN // len(policies))
        Random(f'{seed}:reused-reference-screen').shuffle(order)
        values = [[], []]
        for choice in order:
            checked = trials.sample(policies[choice], 'reused_reference_screen')
            if checked is None:
                return (), 'passive_scope_unverified'
            values[choice].append(checked[1] - trials.floor)
        current, rebound = map(mean, values)
        width = 1. - trials.floor
        selected = rebound >= max(RETAINED * self.anchor, current + ADVANTAGE * width, binding.SCREEN_GAIN * width)
        self.reuse_events.append(dict(start=start, matched=len(mapping), selected=selected, incumbent=current,
                                      rebound=rebound, charge=trials.world.spent-start))
        return (proposed, 'passive_binding_candidate') if selected else ((), 'passive_binding_declined')

    def propose(self, trials, reference, commands, seed):
        rules, stage = self.propose_with_reference(trials, reference, commands, seed)
        if rules or not trials.clean:
            return rules, stage
        return super().propose(trials, reference, commands, seed)


def collect(design, identity, arm):
    if arm == ARMS[0]:
        return active.collect(design, identity, active.CHECK, NAMESPACE)
    method = Reuse()

    def admitted(learner, candidate, proof, ordinary, floor):
        method.admitted(learner, candidate, proof, ordinary, floor)

    with (patch.multiple(live, nominate=method.nominate, restore=active.restore),
          patch.object(active.prior, 'admitted', admitted),
          patch.object(receipts, 'checked_return', method.inspect_return)):
        header, trace = live.collect(design, identity, live.HISTORY, NAMESPACE)
    if not trace.get('refused'):
        trace.update(binding_events=method.events, passive_events=method.reuse_events)
    return header, trace


def evaluate(case):
    panel, identity = case
    family, law, draw = identity
    result, shared = [], None
    for arm in ARMS:
        header, trace = collect(import_module(panel), identity, arm)
        if shared is not None and shared != header:
            raise ValueError('the timing comparison must use the same edit and assessment clocks')
        shared = header
        wire = json.dumps(trace, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
        base = dict(family=family, law=law, draw=draw, arm=arm, refused=bool(trace.get('refused')),
                    spent=trace['spent'], trace_sha256=sha256(wire).hexdigest())
        if trace.get('refused'):
            result.append(base)
            continue
        events = trace.get('passive_events', [])
        offered = {event['start'] for event in events if event['selected']}
        repairs = [trial for trial in trace['trials'] if trial['approval'] and trial['start'] >= header['switch']]
        result.append(dict(base, **{phase: trace['scores'][phase]['gain'] for phase in ('early', 'sampled', 'final')},
                           cumulative=trace['cumulative_gain'], raw=trace['any_raw_loss'], paid=trace['paid_loss'],
                           assessment_loss=any(score['raw_loss'] for score in trace['scores'].values()),
                           scope=trace['scope_failure'], exposed=trace['exposed'],
                           repair=min((trial['finish'] - header['switch'] for trial in repairs), default=None),
                           proposals=len(offered), passive_screens=len(events),
                           passive_approvals=sum(trial['start'] in offered for trial in repairs),
                           passive_charge=sum(event['charge'] for event in events),
                           fitting_charge=sum(trial['fit_charge'] for trial in trace['trials']),
                           audit_charge=sum(trial['audit_charge'] for trial in trace['trials'])))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--first-draw', type=int, required=True)
    parser.add_argument('--draws', type=int, default=8)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for group in pool.map(evaluate, binding.cases(args.first_draw, args.draws)) for row in group])
