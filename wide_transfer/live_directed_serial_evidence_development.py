"""Test directed sensing inside the current protected live candidate bank."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import directed_serial_evidence_development as evidence
from wide_transfer import live_quality_repair_reserve_development as reserve
from wide_transfer import live_role_quality_challenger_development as live
from wide_transfer import live_serial_readout_development as serial_service
from wide_transfer.verified_native_routing_support import signature


NAMESPACE = 'disclosed-live-directed-serial-evidence'
RESERVED, DRAWS = 2328699, range(2328700, 2328708)
BASE, UNIFORM, DIRECTED = ARMS = ('frozen_repairs', 'extra_uniform_serial_evidence', 'directed_serial_evidence')
CASES = (*live.CASES, *((evidence.CORRELATION, law) for law in ('stationary', 'observation', 'aliased', 'misdirected')))
proposals = serial_service.ordered.phase.proposals
serial = evidence.serial


def layout_from_tape(data, commands):
    if len(data) < evidence.SCOUT:
        return None
    histories = [(tuple(map(serial.unwrap, words)), actions, reward) for words, actions, reward in data]
    layout = serial.infer(histories[::2], commands)
    if layout is None:
        return None
    check = serial.batches(histories[1::2], layout.reset)
    return layout if serial.checked_layout(check, layout, commands) >= serial.MIN_PROBE_ADVANTAGE else None


def propose_from_current_evidence(trials, layout, commands, reference, seed, arm, telemetry):
    fit = (evidence.Directed(layout, reference.fallback, commands, f'{seed}:serial-fit') if arm == DIRECTED
           else serial.evidence.Uniform(commands, reference.fallback, f'{seed}:serial-fit'))
    raw = live.core.histories(trials.gather(live.core.DeadlineController(fit), evidence.FIT, 'checked_serial_reward_fit'))
    if len(raw) != evidence.FIT:
        return None
    histories = [(tuple(map(serial.unwrap, words)), actions, reward) for words, actions, reward in raw]
    labels, candidate, notes = evidence.learn(histories, commands, layout)
    telemetry.update(notes)
    if labels is None:
        return None
    reference_rule = live.core.DeadlineController(serial_service.Candidate(layout, reference, 'constant', labels))
    candidate_rule = (live.core.DeadlineController(serial_service.Candidate(layout, reference, *candidate))
                      if candidate else reference_rule)
    options = reference_rule, candidate_rule
    random = Random(f'{seed}:serial-policy-screen')
    gains = []
    for _ in range(evidence.SCREEN):
        order = [0, 1]
        random.shuffle(order)
        returns = [0., 0.]
        for index in order:
            reset = trials.sample(options[index], 'checked_serial_policy_screen')
            if reset is None:
                return None
            returns[index] = reset[1]
        gains.append((returns[1] - returns[0]) / (1. - trials.floor))
    telemetry.update(eligible=candidate is not None, screen_lift=mean(gains))
    if candidate is None or min(mean(gains[index::2]) for index in (0, 1)) < evidence.MIN_HALF_LIFT:
        return None
    return candidate_rule if mean(gains) >= evidence.MIN_MEAN_LIFT else None


class Attempt(live.Attempt):
    def __init__(self, *args, evidence_arm, **kwargs):
        super().__init__(*args, **kwargs)
        self.evidence_arm = evidence_arm

    def propose(self, trials, reference, commands, seed):
        inherited, previous = proposals.propose, len(self.events)
        notes, offered = {}, None

        def augment(data, allowed, baseline, horizon, floor, stream):
            nonlocal offered
            bank, shape = inherited(data, allowed, baseline, horizon, floor, stream)
            if any(name.startswith('group_') for name in bank):
                return bank, shape
            layout = layout_from_tape(data, allowed)
            notes['layout'] = layout is not None
            budget = evidence.FIT + 2 * evidence.SCREEN + serial_service.ordered.binding.SCREEN
            if layout is None or trials.available() < budget:
                return bank, shape
            start = trials.world.spent
            offered = propose_from_current_evidence(trials, layout, allowed, baseline, stream, self.evidence_arm, notes)
            notes['charge'] = trials.world.spent - start
            if offered is not None:
                bank[serial_service.NAME] = offered
            return bank, shape

        with patch.object(proposals, 'propose', augment):
            rules, status = super().propose(trials, reference, commands, seed)
        if len(self.events) > previous:
            self.events[-1].update(serial_reward_evidence=notes, directed_offer=offered is not None,
                                   directed_nomination=bool(offered and rules == offered.base.specification))
        return rules, status


def collect(identity, arm):
    panel = evidence.earlier if identity[0] == evidence.CORRELATION else evidence.later
    with patch.multiple(live, panel=panel), patch.object(reserve, 'NAMESPACE', NAMESPACE):
        if arm == BASE:
            return reserve.collect(identity, reserve.LEARNED)
        with patch.object(live, 'Attempt', lambda *args, **kwargs: Attempt(*args, evidence_arm=arm, **kwargs)):
            return reserve.collect(identity, reserve.LEARNED)


def compare(identity):
    (family, law), draw = identity
    shared, output = None, []
    for arm in ARMS:
        header, trace = collect((family, law, draw), arm)
        if shared is not None and shared != header:
            raise ValueError('all live evidence arms must share the hidden edit and independent assessment clocks')
        shared = header
        row = dict(family=family, law=law, draw=draw, arm=arm, refused=bool(trace.get('refused')),
                   spent=trace['spent'], trace=signature(trace))
        if not row['refused']:
            events = trace['binding_events']
            offers = [event for event in events if event.get('directed_offer')]
            nominations = {event['start'] for event in offers if event['directed_nomination']}
            approved = [trial for trial in trace['trials'] if trial['start'] in nominations and trial['approval']]
            if any(not trial['repair_challenges'] for trial in approved if trial['start'] >= header['switch']):
                raise ValueError('directed replacements must retain independent pressure entry')
            row.update(**{phase: score['gain'] for phase, score in trace['scores'].items()},
                       cumulative=trace['cumulative_gain'], layout=sum(bool(event.get('serial_reward_evidence', {}).get('layout'))
                                                                       for event in events),
                       valid_fit=sum(bool(event.get('serial_reward_evidence', {}).get('eligible')) for event in events),
                       offers=len(offers), nominated=len(nominations), approved=len(approved),
                       postedit=sum(trial['start'] >= header['switch'] for trial in approved),
                       charge=sum(event.get('serial_reward_evidence', {}).get('charge', 0) for event in events),
                       raw=trace['any_raw_loss'], paid=trace['paid_loss'], scope=trace['scope_failure'],
                       assessment_loss=any(score['raw_loss'] for score in trace['scores'].values()))
        output.append(row)
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    identities = product(CASES, (RESERVED,) if args.smoke else DRAWS)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for grouped in pool.map(compare, identities) for row in grouped])
