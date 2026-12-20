"""Place supported two-decision programs inside the live certificate service."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import live_serial_readout_development as service
from wide_transfer import paired_commitment_credit_development as base
from wide_transfer.verified_native_routing_support import signature


CORE = service.CORE
CONTROL, PRIMARY = service.PRIMARY, 'checked_pair_program_service'
MODE, NAME = 'checked_pair_program', 'group_checked_pair_program'
RESTORE = service.restore
DRAWS, RESERVED = range(2324800, 2324808), 2324799
NAMESPACE = 'disclosed-live-paired-commitments'
NATIVE = base.disclosed.tasks.NATIVE
CASES = (*base.CASES, *((NATIVE, law) for law in ('aliased', 'misdirected')),
         *((base.disclosed.REFUSAL, law) for law in base.disclosed.regimes(base.disclosed.REFUSAL)))


class Candidate(base.Program):
    def __init__(self, pattern, choices, reference):
        super().__init__(pattern, choices, reference.fallback)
        self.reference = reference

    def start(self, observation):
        word = base.source.unwrap(observation)
        cue = word if word in self.pattern.cues else None
        return self.reference.representation.start(observation), (word, cue, 0, False, cue is not None)

    def advance(self, state, command, observation):
        old_reference, (_, cue, time, completed, valid) = state
        word = base.source.unwrap(observation)
        reference = self.reference.representation.advance(old_reference, command, observation)
        if word in self.pattern.cues:
            return reference, (word, word, 0, False, cue is None or time + 1 == self.pattern.period and completed)
        if cue is None:
            return reference, (word, cue, 0, False, False)
        event = word in self.pattern.events
        compatible = word in self.pattern.filler or event and not completed
        return reference, (word, cue, time + 1, completed or event,
                           valid and compatible and time + 1 < self.pattern.period)

    def action(self, state, remaining, abort=False):
        reference, (word, cue, _, _, valid) = state
        if not valid or cue not in self.choices or abort:
            return self.reference.action(reference, remaining, abort)
        return super().action((word, cue), remaining)

    def contradiction(self, state, command, outcome):
        return not outcome.done and not self.advance(state, command, outcome.observation)[1][-1]

    @property
    def specification(self):
        fields = (tuple(sorted(self.pattern.cues)), tuple(sorted(self.pattern.events)),
                  tuple(sorted(self.pattern.filler)), self.pattern.period)
        return (((CORE.TAG, MODE, (fields, tuple(sorted(self.choices.items())))), ()),)


def restore(underlying, reference, horizon, rules, *, evidence=False):
    if not rules or tuple(rules[0][0][:2]) != (CORE.TAG, MODE):
        return RESTORE(underlying, reference, horizon, rules, evidence=evidence)
    (cues, markers, filler, period), choices = rules[0][0][2]
    pattern = base.Pattern(frozenset(cues), frozenset(markers), frozenset(filler), period)
    return CORE.DeadlineController(Candidate(pattern, {cue: tuple(pair) for cue, pair in choices}, reference))


def offer(data, commands, reference):
    source = [(tuple(map(base.source.unwrap, words)), actions, reward) for words, actions, reward in data]
    middle = len(source) // 2
    pattern = base.infer(source[:middle])
    if pattern is None:
        return None, False
    shapes = [base.decisions(episode, pattern) for episode in source]
    if any(not shape for shape in shapes):
        return None, True
    fitted = base.fit([(shape, episode[-1]) for shape, episode in zip(shapes, source, strict=True)],
                      commands, pattern, 'joint_commitment', local_support=True)
    return (CORE.DeadlineController(Candidate(pattern, fitted, reference)), True) if fitted else (None, True)


class Attempt(service.Attempt):
    def propose(self, trials, reference, commands, seed):
        proposals = service.ordered.phase.proposals
        original, previous, details = proposals.propose, len(self.events), {}

        def added(data, allowed, baseline, horizon, floor, stream):
            candidates, shape = original(data, allowed, baseline, horizon, floor, stream)
            grouped = [name for name in candidates if name.startswith('group_')]
            if len(grouped) > 1:
                return candidates, shape
            candidate, layout = offer(data, allowed, baseline)
            details.update(paired_layout=layout, paired_offered=candidate is not None)
            if candidate is not None:
                if grouped:
                    candidates.pop(grouped[0])
                candidates[NAME] = candidate
            return candidates, shape

        with patch.object(proposals, 'propose', added):
            rules, status = super().propose(trials, reference, commands, seed)
        if len(self.events) > previous:
            self.events[-1].update(details, paired_nominated=bool(rules and rules[0][0][1] == MODE))
        return rules, status


def compared(case):
    (family, law), draw = case
    identity = family, law, draw
    with patch.object(service, 'NAMESPACE', NAMESPACE):
        header, control = service.collect(identity, service.PRIMARY)
        with patch.multiple(service, Attempt=Attempt, restore=restore):
            other, extended = service.collect(identity, service.PRIMARY)
    if header != other:
        raise ValueError('the live scopes must share the same concealed edit and assessment clocks')
    results = []
    for arm, tape in zip((CONTROL, PRIMARY), (control, extended), strict=True):
        record = dict(family=family, law=law, arm=arm, draw=draw, digest=signature(tape),
                      refused=tape.get('refused', False), spent=tape['spent'])
        if not record['refused']:
            events = tape['binding_events']
            starts = {row['start'] for row in events if row.get('paired_nominated')}
            proofs = [trial for trial in tape['trials'] if trial['start'] in starts and trial['approval']]
            record.update(layout=sum(bool(row.get('paired_layout')) for row in events),
                          offers=sum(bool(row.get('paired_offered')) for row in events),
                          nominated=len(starts), approvals=len(proofs),
                          fresh=sum(trial['start'] >= header['switch'] and bool(trial['repair_challenges']) for trial in proofs),
                          early=tape['scores']['early']['gain'], sampled=tape['scores']['sampled']['gain'],
                          final=tape['scores']['final']['gain'], active=tape['scores']['final']['active'],
                          cumulative=tape['cumulative_gain'], raw=tape['any_raw_loss'], paid=tape['paid_loss'],
                          scope=tape['scope_failure'], assessment_loss=any(score['raw_loss'] for score in tape['scores'].values()))
        results.append(record)
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=5)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    draws = (RESERVED,) if args.smoke else DRAWS
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        output = [row for group in executor.map(compared, product(CASES, draws)) for row in group]
    write_csv(args.output, output)
