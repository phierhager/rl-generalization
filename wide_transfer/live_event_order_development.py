"""Connect checked event-order queries to the frozen live protected service."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path
from random import Random
from statistics import mean
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import checked_event_order as event
from wide_transfer import live_report_group_development as phase
from wide_transfer import protected_event_order_queries as ordered


CONTROL, FIXED, ADAPTIVE = ARMS = phase.COHERENT, 'live_event_order_fixed_queries', 'live_event_order_adaptive_queries'
MODE = 'checked_ordered_event_program'
NAMESPACE = 'disclosed-live-checked-event-order-service'
ENGINEERING = 2295999
live, parents, binding, previous = phase.live, phase.parents, phase.binding, phase.previous


def restore(underlying, reference, horizon, policy, *, evidence=False):
    tag, mode, payload = policy[0][0]
    if tag != live.TAG or mode != MODE:
        return phase.restore(underlying, reference, horizon, policy, evidence=evidence)
    structure, commands = payload
    return live.DeadlineController(event.OrderedPolicy(event.OrderedReports(*structure), commands, reference))


def executable(candidate):
    actor = candidate.base
    if not isinstance(actor, event.OrderedPolicy):
        return phase.executable(candidate)
    structure = actor.structure
    rules = (structure.start, structure.commit, structure.labels), tuple(actor.actions[tag] for tag in structure.labels)
    return (((live.TAG, MODE, rules), ()),)


class Attempt(phase.Attempt):
    def __init__(self, arm):
        super().__init__(coherent=True)
        self.arm = ordered.FIXED if arm == FIXED else ordered.ADAPTIVE

    def supplement(self, trials, reference, commands, repeat, first, structure, count, seed):
        versions = ordered.MeasuredBindings(structure, commands, seed)
        for history in first:
            versions.update(history, trials.floor)
        measured, queries = [], 0
        for index in range(count - len(first)):
            chosen = versions.choose(index, self.arm) if index < ordered.QUERIES else None
            actor = repeat if chosen is None else live.DeadlineController(event.OrderedPolicy(structure, chosen, reference))
            trial = trials.sample(actor, 'live_ordered_binding_query')
            if trial is None:
                return (), None, queries
            history, = live.histories((trial,))
            measured.append(history)
            versions.update(history, trials.floor)
            queries += chosen is not None
        return tuple(measured), versions, queries

    @staticmethod
    def periodic(trials, reference, commands, repeat, first, count, seed):
        first += tuple(live.histories(trials.gather(repeat, count - phase.QUERIES - len(first), 'group_stage_scout')))
        structure = phase.reports.infer(first)
        pool = list(phase.reports.programs(structure, commands, f'{seed}:coherent-discovery', phase.QUERIES)) if structure else []
        if len(pool) < 2:
            sampled = trials.gather(repeat, phase.QUERIES, 'repeated_group_stage_fit')
        else:
            Random(f'{seed}:group-policy-order').shuffle(pool)
            sampled = []
            for turn in range(phase.QUERIES):
                roles, labels = pool[turn % len(pool)]
                actor = live.DeadlineController(phase.reports.GroupedPolicy(structure, roles, labels, reference))
                trial = trials.sample(actor, 'checked_group_binding_fit')
                if trial is None:
                    break
                sampled.append(trial)
        return first, tuple(live.histories(sampled)), structure, len(pool)

    def propose(self, trials, reference, commands, seed):
        archived = self.archive.fit and self.archive.commands == commands
        count = binding.CURRENT if archived else previous.base.SOURCE
        if trials.available() < count + binding.SCREEN:
            return (), 'binding_budget_limited'
        start, horizon = trials.world.spent, trials.span - 1
        repeat = live.DeadlineController(binding.exploration.Repeated(commands, reference.fallback, f'{seed}:binding-scout'))
        first = tuple(live.histories(trials.gather(repeat, ordered.SCOUT, 'group_stage_scout')))
        if not trials.clean or len(first) != ordered.SCOUT:
            return (), 'binding_scope_unverified'
        structure = event.infer(first)
        versions, ordered_queries, grouping, quota = None, 0, None, 0
        if structure and len(structure.labels) <= len(commands):
            later, versions, ordered_queries = self.supplement(trials, reference, commands, repeat, first,
                                                               structure, count, seed)
        else:
            first, later, grouping, quota = self.periodic(trials, reference, commands, repeat, first, count, seed)
        collected = first + later
        if not trials.clean or len(collected) != count:
            return (), 'binding_scope_unverified'
        candidates, _ = phase.proposals.propose(collected, commands, reference, horizon, trials.floor, seed)
        ordered_binding = versions.selection() if versions is not None else None
        if ordered_binding is not None:
            candidates = {name: actor for name, actor in candidates.items() if not name.startswith('group_')}
            candidates['group_ordered'] = live.DeadlineController(event.OrderedPolicy(structure, ordered_binding, reference))
        groups = [name for name in candidates if name.startswith('group_')]
        comparison = [name for name in candidates if name in ('fresh', 'credit')]
        if groups and 'credit' not in comparison:
            order = ['fresh'] * (binding.SCREEN - len(groups)) + groups
        else:
            order = (comparison + groups) * (binding.SCREEN // len(comparison + groups))
        if len(order) != binding.SCREEN:
            raise ValueError('retain the six matched screen resets')
        Random(f'{seed}:credit-screen').shuffle(order)
        scores = {name: [] for name in dict.fromkeys(order)}
        for name in order:
            sample = trials.sample(candidates[name], 'observation_binding_return_screen')
            if sample is None:
                return (), 'binding_scope_unverified'
            scores[name].append(sample[1])
        measured = {name: mean(values) for name, values in scores.items()}
        width = 1. - trials.floor
        margin = previous.credit.ADVANTAGE * width
        selected = 'credit' if measured.get('credit', trials.floor) - measured['fresh'] >= margin else 'fresh'
        if groups:
            best = max(groups, key=measured.__getitem__)
            if measured[best] - measured[selected] >= margin:
                selected = best
        accepted = measured[selected] >= trials.floor + binding.SCREEN_GAIN * width
        self.events.append(dict(start=start, source=not bool(archived), mode=selected, accepted=accepted,
                                binding=bool(groups), matches=len(grouping.report_groups) if grouping else 0,
                                charge=trials.world.spent-start, measured=tuple(measured.items()), coherent=quota >= 2,
                                quota=quota, ordered=versions is not None, ordered_queries=ordered_queries,
                                ordered_survivors=len(versions.surviving) if versions is not None else None,
                                ordered_nomination=ordered_binding is not None,
                                followup_positive=sum(raw > trials.floor for _, _, raw in later),
                                fit_positive=sum(raw > trials.floor for _, _, raw in collected)))
        if not accepted:
            return (), 'group_screen_declined'
        policy = executable(candidates[selected])
        fresh = previous.model.fit_returns(collected, commands, previous.model.HISTORY, horizon)
        self.pending = policy, previous.base.Archive(collected, fresh, commands)
        return policy, f'group_screen_{selected}'


def compare(design, identity, namespace=NAMESPACE):
    traces = {}
    shared, traces[CONTROL] = phase.collect(design, identity, phase.COHERENT, namespace)
    for arm in (FIXED, ADAPTIVE):
        with patch.object(parents, 'restore', restore):
            header, traces[arm] = parents.collect(design, identity, arm, method=Attempt(arm), namespace=namespace)
        if header != shared:
            raise ValueError('each service must see identical world and assessment clocks')
    return dict(shared, arms=traces)


def backed_starts(events):
    return {e['start'] for e in events if e.get('ordered_queries', 0) and e['accepted']
            and e['mode'] in ('credit', 'group_ordered')}


def evaluate(case):
    name, identity = case
    panel = import_module(name)
    family, law, draw = identity
    row = compare(panel, identity)
    output = []
    for arm, trace in row['arms'].items():
        digest = sha256(json.dumps(trace, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
        item = dict(family=family, law=law, draw=draw, arm=arm, refused=bool(trace.get('refused')),
                    spent=trace['spent'], trace_sha256=digest)
        if not item['refused']:
            events = trace['binding_events']
            starts = {event['start'] for event in events if event['accepted'] and event['mode']=='group_ordered'}
            admitted = [trial for trial in trace['trials'] if trial['approval'] and trial['route']==live.TAG]
            backed = [trial for trial in admitted if trial['start'] in backed_starts(events)]
            approvals = [trial for trial in admitted if trial['start'] in starts]
            item.update(event_backed_approvals=len(backed),
                        event_backed_repairs=sum(t['start'] >= row['switch'] for t in backed),
                        ordered_fits=sum(e.get('ordered', False) for e in events),
                        ordered_queries=sum(e.get('ordered_queries', 0) for e in events),
                        ordered_approvals=len(approvals), ordered_repairs=sum(t['start'] >= row['switch'] for t in approvals),
                        raw=trace['any_raw_loss'], paid=trace['paid_loss'], scope=trace['scope_failure'],
                        **{clock: value['gain'] for clock, value in trace['scores'].items()})
        output.append(item)
    return output


def engineering():
    for panel in (ordered.design, previous.disclosed):
        for family in panel.FAMILIES:
            for law in panel.regimes(family):
                yield panel.__name__, (family, law, ENGINEERING)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--workers', type=int, default=6)
    args = cli.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for batch in pool.map(evaluate, engineering()) for row in batch])
