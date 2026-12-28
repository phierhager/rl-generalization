"""Connect report-group programs to the existing live admission and repair service."""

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
from wide_transfer import observation_live_credit_development as previous
from wide_transfer import observed_report_structure as reports
from wide_transfer import observed_report_structure_development as proposals


CONTROL, GROUPED, COHERENT = ARMS = previous.PRIMARY, 'report_groups_with_repeated_scout', 'report_groups_with_coherent_queries'
MODE = 'checked_report_group_program'
NAMESPACE = 'disclosed-live-checked-report-group-service'
ENGINEERING = 2293999
QUERIES = 8
parents, binding, live = previous.portfolio, previous.binding, previous.live


def restore(underlying, reference, horizon, policy, *, evidence=False):
    tag, mode, payload = policy[0][0]
    if tag != live.TAG or mode != MODE:
        return previous.restore(underlying, reference, horizon, policy, evidence=evidence)
    structure, alignment, labels = payload
    return live.DeadlineController(reports.GroupedPolicy(reports.ReportStructure(*structure), alignment, labels, reference))


def executable(candidate):
    actor = candidate.base
    if isinstance(actor, reports.GroupedPolicy):
        payload = actor.structure.record(), actor.assignments, actor.commands
        return (((live.TAG, MODE, payload), ()),)
    return actor.specification


class Attempt(previous.Attempt):
    def __init__(self, coherent):
        super().__init__()
        self.coherent = coherent

    def propose(self, trials, reference, commands, seed):
        archived = self.archive.fit and self.archive.commands == commands
        count = binding.CURRENT if archived else previous.base.SOURCE
        if trials.available() < count + binding.SCREEN:
            return (), 'binding_budget_limited'
        start, horizon = trials.world.spent, trials.span - 1
        logger = live.DeadlineController(binding.exploration.Repeated(commands, reference.fallback, f'{seed}:binding-scout'))
        first = tuple(live.histories(trials.gather(logger, count-QUERIES, 'group_stage_scout')))
        if not trials.clean or len(first) != count-QUERIES:
            return (), 'binding_scope_unverified'
        structure = reports.infer(first)
        pool = list(reports.programs(structure, commands, f'{seed}:coherent-discovery', QUERIES)) if structure else []
        coherent = self.coherent and len(pool) >= 2
        if coherent:
            Random(f'{seed}:group-policy-order').shuffle(pool)
            sampled = []
            for turn in range(QUERIES):
                alignment, labels = pool[turn % len(pool)]
                actor = live.DeadlineController(reports.GroupedPolicy(structure, alignment, labels, reference))
                checked = trials.sample(actor, 'checked_group_binding_fit')
                if checked is None:
                    return (), 'binding_scope_unverified'
                sampled.append(checked)
        else:
            sampled = trials.gather(logger, QUERIES, 'repeated_group_stage_fit')
        later = tuple(live.histories(sampled))
        if not trials.clean or len(later) != QUERIES:
            return (), 'binding_scope_unverified'
        collected = first + later
        candidates, _ = proposals.propose(collected, commands, reference, horizon, trials.floor, seed)
        groups = [name for name in candidates if name.startswith('group_')]
        comparison = [name for name in candidates if name in ('fresh', 'credit')]
        if groups and 'credit' not in comparison:
            order = ['fresh'] * (binding.SCREEN - len(groups)) + groups
        else:
            order = (comparison + groups) * (binding.SCREEN // len(comparison + groups))
        if len(order) != binding.SCREEN:
            raise ValueError('the live service must keep its registered screen budget')
        Random(f'{seed}:credit-screen').shuffle(order)
        scores = {name: [] for name in dict.fromkeys(order)}
        for name in order:
            checked = trials.sample(candidates[name], 'observation_binding_return_screen')
            if checked is None:
                return (), 'binding_scope_unverified'
            scores[name].append(checked[1])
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
                                binding=bool(groups), matches=len(structure.report_groups) if structure else 0,
                                charge=trials.world.spent-start, measured=tuple(measured.items()),
                                coherent=coherent, quota=len(pool), fit_positive=sum(raw > trials.floor for _,_,raw in collected),
                                followup_positive=sum(raw > trials.floor for _,_,raw in later)))
        if not accepted:
            return (), 'group_screen_declined'
        policy = executable(candidates[selected])
        fresh = previous.model.fit_returns(collected, commands, previous.model.HISTORY, horizon)
        self.pending = policy, previous.base.Archive(collected, fresh, commands)
        return policy, f'group_screen_{selected}'


def collect(design, identity, arm, namespace):
    if arm == CONTROL:
        attempt, decode = previous.Attempt(), previous.restore
    else:
        attempt, decode = Attempt(arm == COHERENT), restore
    with patch.object(parents, 'restore', decode):
        return parents.collect(design, identity, arm, method=attempt, namespace=namespace)


def compare(design, identity, namespace=NAMESPACE):
    traces, header = {}, None
    for arm in ARMS:
        matched, traces[arm] = collect(design, identity, arm, namespace)
        if header is not None and matched != header:
            raise ValueError('retain identical evaluation clocks and scope for the group services')
        header = matched
    return dict(header, arms=traces)


def evaluate(case):
    name, identity = case
    design = import_module(name)
    family, law, draw = identity
    row = compare(design, identity)
    output = []
    for arm, trace in row['arms'].items():
        digest = sha256(json.dumps(trace, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
        item = dict(family=family, law=law, draw=draw, arm=arm, refused=bool(trace.get('refused')),
                    spent=trace['spent'], trace_sha256=digest)
        if not item['refused']:
            chosen = {event['start'] for event in trace['binding_events'] if event['accepted']
                      and event['mode'].startswith('group_')}
            admitted = [trial for trial in trace['trials'] if trial['approval'] and trial['route'] == live.TAG
                        and trial['start'] in chosen]
            item.update({clock: value['gain'] for clock, value in trace['scores'].items()},
                        group_nominations=len(chosen), group_approvals=len(admitted),
                        new_group_approvals=sum(t['start'] >= row['switch'] for t in admitted),
                        coherent_fits=sum(event.get('coherent',False) for event in trace['binding_events']),
                        raw=trace['any_raw_loss'], paid=trace['paid_loss'], scope=trace['scope_failure'])
        output.append(item)
    return output


def engineering():
    for name in ('observation_binding_transfer_external', 'observation_refit_transfer_external', 'observation_live_credit_transfer_external'):
        design = import_module(f'wide_transfer.{name}')
        for family in design.FAMILIES:
            for law in design.regimes(family):
                yield design.__name__, (family, law, ENGINEERING)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for group in pool.map(evaluate, engineering()) for row in group])
