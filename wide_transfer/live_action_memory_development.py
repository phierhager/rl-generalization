"""Test whether a certified frame policy can prioritize an independently checked repair."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import checked_action_memory as memory
from wide_transfer import checked_frame_memory as frames
from wide_transfer import frame_policy_transport as transport
from wide_transfer import live_frame_memory_development as previous
from wide_transfer import protected_action_memory_development as fixed


CONTROL, FRESH, WARM = ARMS = previous.CHECKED, 'live_fresh_action_memory', 'live_transported_action_memory'
MODE = 'checked_action_memory_program'
NAMESPACE = 'disclosed-live-action-memory-transport'
ENGINEERING, DRAWS = 2299299, tuple(range(2299300, 2299332))
live = previous.live


def decode(payload):
    frame, (mode, rule) = payload
    opener, commit, slots, consuming = frame
    structure = frames.Frame(opener, commit, tuple(map(tuple, slots)), consuming)
    return structure, frames.Program(mode, tuple((tuple(context), command) for context, command in rule))


def encode(frame, rule):
    return (frame.opener, frame.commit, frame.slots, frame.consuming), (rule.mode, rule.rule)


def restore(underlying, reference, horizon, policy, *, evidence=False):
    tag, mode, payload = policy[0][0]
    if tag == live.TAG and mode == MODE:
        return live.DeadlineController(memory.ActionController(reference, *decode(payload)))
    with patch.object(previous, 'memory', frames):
        return previous.restore(underlying, reference, horizon, policy, evidence=evidence)


def executable(candidate):
    actor = candidate.base
    if isinstance(actor, memory.ActionController):
        toggle = actor.binding.toggle
        mode = memory.STATIC if toggle is None else memory.TOGGLES[actor.binding.commands.index(toggle)]
        program = frames.Program(mode, tuple(actor.binding.choices.items()))
        return (((live.TAG, MODE, encode(actor.frame, program)), ()),)
    with patch.object(previous, 'memory', frames):
        return BASE_EXECUTABLE(candidate)


BASE_EXECUTABLE = previous.executable


class Attempt(previous.Attempt):
    def __init__(self, warm):
        super().__init__()
        self.warm, self.anchor, self.guided = warm, None, set()

    def admitted(self, learner, candidate, proof, ordinary, floor):
        super().admitted(learner, candidate, proof, ordinary, floor)
        if self.warm:
            tag, mode, payload = candidate[2][0][0]
            if tag == live.TAG and mode in (MODE, previous.MODE):
                self.anchor = decode(payload)
            else:
                self.anchor = None

    def search(self, frame, programs, floor):
        search = memory.search(frame, programs, floor)
        distances = transport.priority(frame, self.anchor, programs, memory.TOGGLES)
        if not distances:
            return search

        return transport.PrioritizedQueries(search, distances, self.guided.add)

    def propose(self, trials, reference, commands, seed):
        self.guided = set()
        starts = len(self.events)
        adapter = SimpleNamespace(infer=frames.infer, bank=partial(memory.bank, register=True),
                                  Search=self.search, Controller=memory.controller)
        with patch.multiple(previous, memory=adapter, executable=executable):
            policy, route = super().propose(trials, reference, commands, seed)
        if len(self.events) > starts:
            event = self.events[-1]
            event['prior_queries'] = len(self.guided)
            if policy:
                tag, mode, payload = policy[0][0]
                event['guided_nomination'] = (tag == live.TAG and mode in (MODE, previous.MODE)
                                              and decode(payload)[1] in self.guided)
            else:
                event['guided_nomination'] = False
        return policy, route


def collect(design, identity, arm, namespace=NAMESPACE):
    if arm == CONTROL:
        return previous.collect(design, identity, previous.CHECKED, namespace)
    method = Attempt(arm == WARM)
    with patch.object(previous.parents, 'restore', restore), patch.object(live, 'fit', previous.checked_fit):
        return previous.parents.collect(design, identity, arm, method=method, namespace=namespace)


def compare(design, identity, namespace=NAMESPACE):
    traces, common = {}, None
    for arm in ARMS:
        header, traces[arm] = collect(design, identity, arm, namespace)
        if common is not None and common != header:
            raise ValueError('all treatments must face the same changes and assessment clocks')
        common = header
    return dict(common, arms=traces)


def roster(draw, draws=1):
    for identity in fixed.roster(draw, draws):
        yield fixed.panel(identity[0]).__name__, identity


def evaluate(case):
    name, identity = case
    design = import_module(name)
    row = compare(design, identity)
    family, law, draw = identity
    output = []
    for arm, trace in row['arms'].items():
        item = dict(family=family, law=law, draw=draw, arm=arm, spent=trace['spent'], refused=bool(trace.get('refused')),
                    trace_sha256=sha256(json.dumps(trace, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest())
        if not item['refused']:
            edited = [fit for fit in trace['binding_events'] if fit['start'] >= row['switch']]
            approvals = [trial for trial in trace['trials'] if trial['approval']]
            prior_starts = {fit['start'] for fit in edited if fit.get('prior_queries') and fit['accepted']}
            guided_starts = {fit['start'] for fit in edited if fit.get('guided_nomination')}
            after = [trial for trial in approvals if trial['start'] >= row['switch'] and trial['finish'] <= row['clocks']['final']]
            transported = [trial for trial in after if trial['start'] in prior_starts and trial['route'] == live.TAG]
            item.update(initial_approval=any(trial['finish'] < row['switch'] for trial in approvals),
                        prior_fits=sum(bool(fit.get('prior_queries')) for fit in edited),
                        prior_queries=sum(fit.get('prior_queries', 0) for fit in edited),
                        prior_approval=bool(transported), prior_approval_checked=any(trial['repair_challenges'] for trial in transported),
                        guided_approval=any(trial['start'] in guided_starts for trial in transported),
                        edited_fits=len(edited), fresh_approval=bool(after),
                        first_fresh=min((trial['finish']-row['switch'] for trial in after), default=None),
                        checked=any(trial['repair_challenges'] for trial in after),
                        active=trace['scores']['final']['active'], exposed=trace['exposed'],
                        operating_raw=trace['any_raw_loss'], assessment_raw=any(score['raw_loss'] for score in trace['scores'].values()),
                        paid=trace['paid_loss'], scope=trace['scope_failure'], cumulative=trace['cumulative_gain'],
                        **{phase: score['gain'] for phase, score in trace['scores'].items()})
        output.append(item)
    return output


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--draw', type=int, default=ENGINEERING)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--workers', type=int, default=4)
    args = cli.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for batch in pool.map(evaluate, roster(args.draw)) for row in batch])
