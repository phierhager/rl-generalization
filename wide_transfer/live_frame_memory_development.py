"""Offer checked frame memory through the frozen live event-order service."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import checked_frame_memory as memory
from wide_transfer import live_event_order_development as previous
from wide_transfer import live_event_order_external as disclosed
from wide_transfer.live_event_order_external_tasks import WAVE
from wide_transfer import observed_dynamics_service as pressure


INCUMBENT, COMPOSED, CHECKED = ARMS = previous.ADAPTIVE, 'live_composed_frame_memory', 'live_framed_memory_checked_readmission'
NAMESPACE = 'disclosed-live-framed-memory-and-readmission'
ENGINEERING = 2297999
REGRESSION = (('aliased', 2296056), ('misdirected', 2296520))
MODE = 'checked_framed_memory_program'
ORDERED_EVENT = previous.event
live, parents, phase = previous.live, previous.parents, previous.phase


@dataclass(frozen=True)
class FrameOffer:
    frame: memory.Frame
    programs: tuple[memory.Program, ...]

    # A joint frame uses a command assignment over groups, not an injective label map.
    labels = ()


class FrameEvidence:
    def __init__(self, search, floor):
        self.search, self.floor = search, floor

    @property
    def surviving(self):
        return tuple(program for program, scores in self.search.queried.items() if any(value > self.floor for value in scores))

    def selection(self):
        return self.search.nominate(self.floor)


def restore(underlying, reference, horizon, policy, *, evidence=False):
    tag, mode, payload = policy[0][0]
    if tag != live.TAG or mode != MODE:
        return previous.restore(underlying, reference, horizon, policy, evidence=evidence)
    frame, (choice, rule) = payload
    program = memory.Program(choice, tuple((tuple(context), action) for context, action in rule))
    return live.DeadlineController(memory.Controller(reference, memory.Frame(*frame), program))


def executable(candidate):
    actor = candidate.base
    if isinstance(actor, memory.Controller):
        frame = actor.frame
        specification = frame.opener, frame.commit, frame.slots, frame.consuming
        program = actor.mode, tuple(actor.actions.items())
        return (((live.TAG, MODE, (specification, program)), ()),)
    if isinstance(actor, ORDERED_EVENT.OrderedPolicy):
        structure = actor.structure
        rules = (structure.start, structure.commit, structure.labels), tuple(actor.actions[tag] for tag in structure.labels)
        return (((live.TAG, previous.MODE, rules), ()),)
    return phase.executable(candidate)


def actor_for(structure, binding, reference):
    if isinstance(structure, FrameOffer):
        return memory.Controller(reference, structure.frame, binding)
    return ORDERED_EVENT.OrderedPolicy(structure, binding, reference)


class Attempt(previous.Attempt):
    def __init__(self):
        super().__init__(COMPOSED)

    def supplement(self, trials, reference, commands, repeat, first, structure, count, seed):
        if not isinstance(structure, FrameOffer):
            return super().supplement(trials, reference, commands, repeat, first, structure, count, seed)
        search = memory.Search(structure.frame, structure.programs, trials.floor)
        for history in first:
            search.observe(history)
        measured, queried = [], 0
        for index in range(count-len(first)):
            chosen = search.query() if index < previous.ordered.QUERIES else None
            actor = live.DeadlineController(actor_for(structure, chosen, reference)) if chosen else repeat
            trial = trials.sample(actor, 'live_framed_memory_query')
            if trial is None:
                return (), None, queried
            history, = live.histories((trial,))
            measured.append(history)
            search.observe(history, chosen)
            queried += chosen is not None
        return tuple(measured), FrameEvidence(search, trials.floor), queried

    def propose(self, trials, reference, commands, seed):
        featured = None
        stage_count = len(self.events)

        def infer(histories):
            nonlocal featured
            frame = memory.infer(histories)
            if frame is not None:
                state = reference.representation.start(histories[0][0][0])
                incumbent = reference.action(state, trials.span - 1)
                programs = memory.bank(frame, commands, incumbent, True, seed)
                if programs:
                    featured = FrameOffer(frame, programs)
                    return featured
            return ORDERED_EVENT.infer(histories)

        dispatch = SimpleNamespace(infer=infer, OrderedPolicy=actor_for)
        with patch.multiple(previous, event=dispatch, executable=executable):
            policy, route = super().propose(trials, reference, commands, seed)
        if featured is not None and len(self.events) > stage_count:
            event = self.events[-1]
            event.update(framed='consuming' if featured.frame.consuming else 'joint_slots',
                         framed_queries=event['ordered_queries'], framed_positive_candidates=event['ordered_survivors'],
                         framed_nomination=event['ordered_nomination'], ordered=False, ordered_queries=0,
                         ordered_nomination=False, ordered_survivors=None)
            if event['mode'] == 'group_ordered':
                event['mode'] = 'group_framed'
                if policy:
                    route = 'group_screen_group_framed'
        return policy, route


def checked_fit(learner, world, reference, capability, deadline, seed, floor, score, **settings):
    if not learner.renewal.leases:
        return BASE_FIT(learner, world, reference, capability, deadline, seed, floor, score, **settings)
    reserve = (len(capability.catalogue.names)-1) * pressure.REPAIR_CHALLENGES * (world.interface.horizon+1)
    choices, status, details = BASE_FIT(learner, world, reference, capability, max(world.spent, deadline-reserve),
                                        seed, floor, score, **settings)
    if not choices:
        return choices, status, details
    challenge = any(stage == 'precertification_command_pair' for stage, *rest in details['source'])
    if challenge:
        return choices, status, details
    reason = pressure.repair_challenge(world, reference, capability, deadline, seed, floor, score, details)
    if reason is None:
        return choices, status, details
    details['route'] = reason
    if reason == 'command_pair_pressure_loss':
        learner.renewal.fault_seen = True
    return (), 'mode_mismatch' if reason == 'mode_mismatch' else 'complete', details


BASE_FIT = live.fit


def collect(design, identity, arm, namespace=NAMESPACE):
    method = previous.Attempt(arm) if arm == INCUMBENT else Attempt()
    fit = checked_fit if arm == CHECKED else BASE_FIT
    with patch.object(parents, 'restore', restore), patch.object(live, 'fit', fit):
        return parents.collect(design, identity, arm, method=method, namespace=namespace)


def compare(design, identity, namespace=NAMESPACE):
    traces, common = {}, None
    for arm in ARMS:
        header, traces[arm] = collect(design, identity, arm, namespace)
        if common is not None and common != header:
            raise ValueError('all candidates must face the original matched change and assessment clocks')
        common = header
    return dict(common, arms=traces)


def framed_starts(events):
    return {event['start'] for event in events if event.get('framed_queries') and event['accepted']
            and event['mode'] in ('credit', 'group_framed')}


def evaluate(case):
    name, identity, namespace = case
    design = import_module(name)
    family, law, draw = identity
    row = compare(design, identity, namespace)
    records = []
    for arm, trace in row['arms'].items():
        encoded = json.dumps(trace, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
        item = dict(family=family, law=law, draw=draw, arm=arm, namespace=namespace, spent=trace['spent'],
                    refused=bool(trace.get('refused')), trace_sha256=sha256(encoded).hexdigest())
        if not item['refused']:
            events = trace['binding_events']
            backed = framed_starts(events)
            approvals = [trial for trial in trace['trials'] if trial['approval'] and trial['route'] == live.TAG]
            item.update(framed_fits=sum(bool(event.get('framed')) for event in events),
                        framed_queries=sum(event.get('framed_queries', 0) for event in events),
                        framed_approvals=sum(trial['start'] in backed for trial in approvals),
                        framed_repairs=sum(trial['start'] in backed and trial['start'] >= row['switch'] for trial in approvals),
                        successful_postedit_checks=sum(trial['repair_challenges'] for trial in trace['trials']
                                                       if trial['approval'] and trial['start'] >= row['switch']),
                        pressure_declines=sum(trial['failed_repair_challenge'] for trial in trace['trials']),
                        raw=trace['any_raw_loss'], paid=trace['paid_loss'], scope=trace['scope_failure'],
                        **{clock: score['gain'] for clock, score in trace['scores'].items()})
        records.append(item)
    return records


def engineering():
    for family in disclosed.FAMILIES:
        for law in disclosed.regimes(family):
            yield disclosed.__name__, (family, law, ENGINEERING), NAMESPACE
    for law, draw in REGRESSION:
        yield disclosed.__name__, (WAVE, law, draw), disclosed.study.NAMESPACE


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--workers', type=int, default=4)
    args = cli.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for group in pool.map(evaluate, engineering()) for row in group])
