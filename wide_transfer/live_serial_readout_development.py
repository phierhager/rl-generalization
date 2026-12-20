"""Offer checked serial dependence inside the frozen live screening and repair budget."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
import json
from pathlib import Path
from statistics import mean
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import checked_serial_readout_development as serial
from wide_transfer import live_checked_inventory_scope_runner as inventory
from wide_transfer import live_event_order_development as ordered
from wide_transfer import live_inventory_scope_transfer_external as panel
from wide_transfer.approval_freshness_attribution import stages
from wide_transfer.verified_native_routing_support import signature


CORE = inventory.parent.learner.live
TAG, NAME = 'checked_serial_dependence', 'group_serial_dependence'
CONTROL, PRIMARY = 'frozen_inventory_service', 'checked_serial_readout_service'
NAMESPACE = 'disclosed-live-checked-serial-readout'
RESERVED, DRAWS = 2323499, range(2323500, 2323508)
ADVERSE = 'aliased', 'misdirected'
CASES = (*serial.CASES, *((panel.tasks.CORRELATION, law) for law in ADVERSE),
         *((panel.REFUSAL, law) for law in panel.regimes(panel.REFUSAL)))
MIN_PAIRED_REPORTS, MIN_COVARIANCE = 12, .20
restore_inventory = inventory.restore


def dependence(episodes, readout, remainder):
    """Compare separated transition signs within the same batch."""
    pairs = []
    for lots, _ in episodes:
        for words, _ in lots:
            signs = []
            last, previous = None, 0
            for age, word in enumerate(words):
                if word in readout.decisions:
                    break
                if word in readout.signals:
                    if last is not None and (age - previous) % 2 == remainder:
                        signs.append(1 if word == last else -1)
                    last, previous = word, age
            if len(signs) >= 2:
                pairs.append((signs[0], signs[1]))
    if len(pairs) < MIN_PAIRED_REPORTS:
        return len(pairs), 0.
    first, second = zip(*pairs, strict=True)
    covariance = mean(a * b for a, b in pairs) - mean(first) * mean(second)
    return len(pairs), covariance


class Candidate(serial.Actor):
    def __init__(self, readout, reference, arm, labels):
        super().__init__(readout, reference.fallback, arm, labels)
        self.reference = reference

    def start(self, observation):
        return super().start(observation), self.reference.representation.start(observation)

    def advance(self, state, command, observation):
        return (super().advance(state[0], command, observation),
                self.reference.representation.advance(state[1], command, observation))

    def action(self, state, remaining, abort=False):
        (word, time, *_), reference_state = state
        valid = word in (self.readout.reset, self.readout.absent, *self.readout.signals,
                         *self.readout.decisions, *self.readout.after)
        if abort or not valid or time >= self.readout.period:
            return self.reference.action(reference_state, remaining, abort)
        return super().action(state[0], remaining, abort)

    def contradiction(self, state, _command, result):
        if result.done:
            return False
        word, time, *_ = state[0]
        upcoming = serial.unwrap(result.observation)
        readout = self.readout
        if upcoming == readout.reset:
            return time + 1 != readout.period
        if time + 1 >= readout.period:
            return True
        if word in readout.decisions or word in readout.after:
            return upcoming not in readout.after
        return upcoming not in (readout.absent, *readout.signals, *readout.decisions)

    @property
    def specification(self):
        layout = self.readout
        encoded = (layout.reset, layout.period, tuple(sorted(layout.decisions)), layout.absent,
                   layout.signals, tuple(sorted(layout.after)), layout.probe)
        return (((CORE.TAG, TAG, (encoded, self.arm, self.labels)), ()),)


def restore(underlying, reference, horizon, rules, *, evidence=False):
    if not rules or tuple(rules[0][0][:2]) != (CORE.TAG, TAG):
        return restore_inventory(underlying, reference, horizon, rules, evidence=evidence)
    layout, feature, labels = rules[0][0][2]
    marker, period, decisions, missing, signals, after, probe = layout
    readout = serial.Readout(marker, period, frozenset(decisions), missing, tuple(signals), frozenset(after), probe)
    return CORE.DeadlineController(Candidate(readout, reference, feature, tuple(labels)))


def offer(data, commands, reference):
    histories = [(tuple(map(serial.unwrap, words)), actions, value) for words, actions, value in data]
    split = len(histories) // 2
    layout = serial.infer(histories[:split], commands)
    if layout is None:
        return None, dict(serial_layout=False)
    first = serial.batches(histories[:split], layout.reset)
    second = serial.batches(histories[split:], layout.reset)
    strength = serial.checked_layout(second, layout, commands)
    notes = dict(serial_layout=True, serial_probe_lift=strength, serial_period=layout.period)
    if strength < serial.MIN_PROBE_ADVANTAGE:
        return None, notes
    results = [min(dependence(fold, layout, parity)[1] for fold in (first, second)) for parity in range(2)]
    parity = max(range(2), key=results.__getitem__)
    arm = 'odd_gap' if parity else 'even_gap'
    notes.update(serial_covariance=tuple(results), serial_representation=arm)
    if results[parity] < MIN_COVARIANCE:
        return None, notes
    labels, observations, _, _ = serial.fit(first + second, layout, commands, arm)
    notes.update(serial_contrast=labels[0] != labels[2], serial_extremes=(float(observations[0]), float(observations[2])))
    if labels[0] == labels[2] or min(observations[0], observations[2]) < 1.:
        return None, notes
    return CORE.DeadlineController(Candidate(layout, reference, arm, labels)), notes


class Attempt(inventory.Attempt):
    def propose(self, trials, reference, commands, seed):
        proposals = ordered.phase.proposals
        previous, before, details = proposals.propose, len(self.events), {}

        def extend(data, allowed, baseline, horizon, floor, stream):
            candidates, shape = previous(data, allowed, baseline, horizon, floor, stream)
            if any(name.startswith('group_') for name in candidates):
                return candidates, shape
            actor, report = offer(data, allowed, baseline)
            details.update(report, serial_offered=actor is not None)
            if actor is not None:
                candidates[NAME] = actor
            return candidates, shape

        with patch.object(proposals, 'propose', extend):
            rules, status = super().propose(trials, reference, commands, seed)
        if len(self.events) > before:
            self.events[-1].update(details, serial_nominated=bool(rules and rules[0][0][1] == TAG))
        return rules, status


def collect(identity, arm):
    basis = 'inventory_scope_reassigned'
    if arm == CONTROL:
        return inventory.collect(panel, identity, basis, NAMESPACE)
    with patch.multiple(inventory, Attempt=Attempt, restore=restore):
        return inventory.collect(panel, identity, basis, NAMESPACE)


def measure(identity):
    (family, law), draw = identity
    header, baseline = collect((family, law, draw), CONTROL)
    comparison, enhanced = collect((family, law, draw), PRIMARY)
    if header != comparison:
        raise ValueError('the serial offer must share the concealed arbitrary edit and evaluation clocks')
    rows = []
    for arm, trace in zip((CONTROL, PRIMARY), (baseline, enhanced), strict=True):
        source = dict(family=family, law=law, draw=draw, arm=arm, trace=signature(trace), spent=trace['spent'],
                      refused=trace.get('refused', False))
        if source['refused']:
            rows.append(source)
            continue
        events = trace['binding_events']
        starts = {event['start'] for event in events if event.get('serial_nominated')}
        approvals = [trial for trial in trace['trials'] if trial['start'] in starts and trial['approval']]
        fresh = [trial for trial in approvals if trial['start'] >= header['switch'] and trial['repair_challenges']]
        first = min(fresh, key=lambda trial: trial['finish'], default=None)
        final = trace['scores']['final']
        latest = max((trial for trial in trace['trials'] if trial['approval'] and trial['finish'] <= header['clocks']['final']),
                     key=lambda trial: trial['finish'], default=None)
        rows.append(dict(source, serial_layouts=sum(bool(row.get('serial_layout')) for row in events),
                         serial_offers=sum(bool(row.get('serial_offered')) for row in events), serial_nominations=len(starts),
                         serial_approvals=len(approvals), fresh_serial=len(fresh),
                         early_window=header['clocks']['early'] - header['switch'],
                         first_repair_wait=first['start'] - header['switch'] if first else None,
                         first_repair_fit=first['fit_charge'] if first else None,
                         first_repair_audit=first['audit_charge'] if first else None,
                         first_repair_finish=first['finish'] - header['switch'] if first else None,
                         serial_at_final=bool(final['active'] and latest and latest['start'] in starts),
                         final_stage=stages(header, trace, panel.FAMILIES[family].baseline, 'final'),
                         early=trace['scores']['early']['gain'], sampled=trace['scores']['sampled']['gain'],
                         final=final['gain'], active=final['active'], cumulative=trace['cumulative_gain'],
                         raw=trace['any_raw_loss'], paid=trace['paid_loss'], scope=trace['scope_failure'],
                         assessment_loss=any(score['raw_loss'] for score in trace['scores'].values())))
    return rows


def roundtrip():
    from types import SimpleNamespace

    readout = serial.Readout(0, 6, frozenset({8}), 3, (4, 5), frozenset({9}), 1)
    reference = SimpleNamespace(fallback=-1)
    candidate = Candidate(readout, reference, 'odd_gap', (3, 2, 2))
    packed = json.loads(json.dumps(candidate.specification))
    if restore(None, reference, 20, packed).base.specification != candidate.specification:
        raise ValueError('the delayed policy must preserve its complete decision rule on restoration')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    roundtrip()
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        draws = (RESERVED,) if args.smoke else DRAWS
        write_csv(args.output, [row for pair in executor.map(measure, product(CASES, draws)) for row in pair])
