"""Test checked complete and partial readout transport through unchanged live admission."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from importlib import import_module
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import observation_binding_live_development as prior
from wide_transfer import observation_payoff_binding_development as development
from wide_transfer import prefix_comparison_transfer_external as controls
from wide_transfer import observation_binding_transfer_external as disclosed


FRESH, PARTIAL, PROFILE, PAYOFF = ARMS = ('fresh_fit', 'partial_composition', 'checked_profile', 'checked_payoff')
COMPOSED = 'checked_partial_observation_composition'
NAMESPACE = 'disclosed-live-payoff-and-profile-observation-binding'
binding, live, model = prior.binding, prior.live, prior.model


class CheckedComposition(development.composition.Composition):
    def __init__(self, archived, current, mapping, specification):
        super().__init__(archived, current, mapping)
        self.specification = specification

    def record(self):
        return dict(observation_composition=self.specification, fallback=self.fallback)

    def contradiction(self, _state, _command, _outcome):
        return False


def restore(underlying, reference, horizon, policy, *, evidence=False):
    tag, mode, payload = policy[0][0]
    if tag != live.TAG or mode != COMPOSED:
        return prior.restore(underlying, reference, horizon, policy, evidence=evidence)
    bound, fresh, mapping = payload
    return live.DeadlineController(CheckedComposition(prior.restore(underlying, reference, horizon, bound, evidence=evidence),
                                                      prior.restore(underlying, reference, horizon, fresh, evidence=evidence),
                                                      dict(mapping), policy))


class Attempt(prior.Attempt):
    def screening_pair(self, incumbent, planned):
        return incumbent, 'complete' if 'complete' in planned else None

    def propose(self, trials, reference, commands, seed):
        if not self.archive.fit or self.archive.commands != commands or self.arm == prior.COLD:
            return super().propose(trials, reference, commands, seed)
        if trials.available() < binding.CURRENT + binding.SCREEN:
            return (), 'binding_budget_limited'

        start, horizon = trials.world.spent, trials.span - 1
        actor = live.DeadlineController(binding.exploration.Repeated(commands, reference.fallback, f'{seed}:binding-scout'))
        collected = tuple(live.histories(trials.gather(actor, binding.CURRENT, 'observation_binding_scout')))
        if len(collected) != binding.CURRENT or not trials.clean:
            return (), 'binding_scope_unverified'
        fresh = model.fit_returns(collected, commands, model.HISTORY, horizon)
        old, source = self.archive.fit, self.archive.source
        folds = [binding.identify(binding.profiles(source[fold::2], commands, horizon, old[0].labels),
                                  binding.profiles(collected[fold::2], commands, horizon)) for fold in (0, 1)]
        mapping = {word: previous for word, previous in folds[0].items() if folds[1].get(word) == previous}
        fresh_rules = prior.rules(fresh, commands)
        planned = {'fresh': fresh_rules}
        incumbent = 'fresh'
        if any(word != previous for word, previous in mapping.items()):
            bound = prior.rules(old, commands, mapping)
            payload = bound, fresh_rules, tuple(mapping.items())
            planned['partial'] = (((live.TAG, COMPOSED, payload), ()),)
            incumbent = 'partial'

        bank = ()
        if self.arm in (PROFILE, PAYOFF):
            old_profiles = binding.profiles(source, commands, horizon, old[0].labels)
            current_profiles = binding.profiles(collected, commands, horizon, fresh[0].labels)
            bank = development.profile_assignments(old_profiles, current_profiles)
        if bank:
            selected = bank[0][1]
            if self.arm == PAYOFF:
                (_, _, selected), _ = development.rank(bank, old, fresh[0], collected, commands, horizon)
            planned['complete'] = prior.rules(old, commands, selected)

        reference_name, challenger = self.screening_pair(incumbent, planned)
        order = [reference_name] * binding.SCREEN
        if challenger:
            order = [reference_name, challenger] * (binding.SCREEN // 2)
            Random(f'{seed}:relative-binding-screen').shuffle(order)
        actors = {name: restore(None, reference, horizon, policy) for name, policy in planned.items() if name in order}
        results = {name: [] for name in actors}
        for name in order:
            checked = trials.sample(actors[name], 'observation_binding_return_screen')
            if checked is None:
                return (), 'binding_scope_unverified'
            results[name].append(checked[1])
        values = {name: mean(outcomes) for name, outcomes in results.items()}
        width = 1. - trials.floor
        improves = challenger is not None and values[challenger] >= values[reference_name] + development.ADVANTAGE * width
        selected = challenger if improves else reference_name
        accepted = values[selected] >= trials.floor + binding.SCREEN_GAIN * width
        self.events.append(dict(start=start, mode=selected, accepted=accepted, binding=incumbent == 'partial',
                                matches=len(mapping), bank=len(bank), charge=trials.world.spent - start,
                                measured=tuple(values.items())))
        if accepted and selected == 'fresh':
            self.pending = fresh_rules, prior.Archive(collected, fresh, commands)
        return (planned[selected], 'payoff_binding_' + selected) if accepted else ((), 'payoff_binding_declined')


def collect(design, identity, arm, *, method=None, namespace=NAMESPACE):
    method = method or Attempt(prior.COLD if arm == FRESH else arm)
    def admit(learner, candidate, proof, ordinary, floor):
        method.admitted(learner, candidate, proof, ordinary, floor)

    with (patch.multiple(live, nominate=method.nominate, restore=restore), patch.object(prior.prior, 'admitted', admit)):
        header, trace = live.collect(design, identity, live.HISTORY, namespace)
    if not trace.get('refused'):
        trace['binding_events'] = method.events
    return header, trace


def cases(first_draw, draws):
    for design, families in ((disclosed, (*disclosed.NOMINATIONS, disclosed.REFUSAL)),
                             (controls, ('irreversible_stochastic_redundant_placement', 'irreversible_delayed_stack_moment'))):
        for family in families:
            for law, draw in product(design.regimes(family), range(first_draw, first_draw + draws)):
                yield design.__name__, (family, law, draw)


def evaluate(case, arms=ARMS, collector=collect):
    name, identity = case
    design, (family, law, draw) = import_module(name), identity
    rows, shared = [], None
    for arm in arms:
        header, trace = collector(design, identity, arm)
        if shared is not None and shared != header:
            raise ValueError('all arms must share the original environment and assessment clocks')
        shared = header
        digest = sha256(json.dumps(trace, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
        row = dict(family=family, law=law, draw=draw, arm=arm, trace_sha256=digest, spent=trace['spent'],
                   refused=bool(trace.get('refused')))
        if not row['refused']:
            edited = [event for event in trace['binding_events'] if event['start'] >= header['switch']]
            approvals = [trial for trial in trace['trials'] if trial['approval'] and trial['start'] >= header['switch']]
            bound_starts = {event['start'] for event in edited if event['mode'] == 'complete' and event['accepted']}
            restored = [trial for trial in approvals if trial['start'] in bound_starts and trial['route'] == live.TAG]
            scores = trace['scores']
            first = min(approvals, key=lambda trial: trial['finish'], default=None)
            row.update({phase: scores[phase]['gain'] for phase in ('early', 'sampled', 'final')},
                       cumulative=trace['cumulative_gain'], exposed=trace['exposed'], operating_loss=trace['any_raw_loss'],
                       paid_loss=trace['paid_loss'], scope_failure=trace['scope_failure'],
                       assessment_loss=any(item['raw_loss'] for item in scores.values()),
                       current_banks=sum(bool(event.get('bank')) for event in edited),
                       partial_matches=max((event['matches'] for event in edited), default=0),
                       binding_charge=sum(event['charge'] for event in edited), full_approved=len(restored),
                       first_full_delay=min((trial['finish']-header['switch'] for trial in restored), default=None),
                       full_by_early=sum(trial['finish'] <= header['clocks']['early'] for trial in restored),
                       full_by_final=sum(trial['finish'] <= header['clocks']['final'] for trial in restored),
                       first_fresh_delay=first['finish']-header['switch'] if first else None,
                       first_fit_charge=first['fit_charge'] if first else None, first_audit_charge=first['audit_charge'] if first else None)
        rows.append(row)
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--first-draw', type=int, required=True)
    parser.add_argument('--draws', type=int, default=12)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for group in pool.map(evaluate, cases(args.first_draw, args.draws)) for row in group])
