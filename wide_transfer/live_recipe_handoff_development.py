"""Reuse authenticated operating readouts to shorten recipe reacquisition."""

import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from itertools import permutations
from pathlib import Path
from random import Random
from statistics import mean
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import checked_additive_recipe as recipes
from wide_transfer import checked_signal_window_handoff_development as receipt
from wide_transfer import history_return_contrast_development as return_model
from wide_transfer import live_action_memory_external as disclosed
from wide_transfer import live_additive_recipe_engineering as service
from wide_transfer import observation_binding_development as binding
from wide_transfer.live_action_memory_external_tasks import ENGRAVE
from wide_transfer.observation_binding_live_development import Archive


BASE, HANDOFF = service.RECIPE, 'live_checked_recipe_handoff'
NAMESPACE = 'engineering-live-recipe-handoff'
ENGINEERING = 2300587
PAIRS = 4
QUERY_CAP = 4
STRONG_RETURN = 0.75
live = service.live
spacing = live.boundary.spacing
MONITOR = spacing.monitor


def checked_chart(chart, histories, fallback):
    """Confirm the retained chart along current complete pairs and their actual commands."""
    effects, readings = dict(chart.effects), dict(chart.counts)
    tested = set()
    for words, commands, _ in histories:
        if len(words) < len(commands):
            return False
        ordinary = commands[:-1] if commands and commands[-1] == fallback else commands
        path = [(word, action) for observation, action in zip(words[:len(ordinary)], ordinary, strict=True)
                if (word := return_model.unwrap(observation)) != chart.idle]
        if len(path) < 2 * chart.period or len(path) % chart.period:
            return False
        if any(type(word) is not int for word, _ in path):
            return False
        if any(word not in readings for word, _ in path[::chart.period]):
            return False
        for index, ((before, action), (after, _)) in enumerate(zip(path[:-1], path[1:], strict=True)):
            if index % chart.period == chart.period - 1:
                continue
            if effects.get(action) != chart.delta(before, after):
                return False
            tested.add(action)
    return tested == set(effects)


def monitor(batch):
    parent = MONITOR(batch)

    def factory(frame, roles):
        class Renewal(parent(frame, roles)):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.recipe_actor = None
                self.recipe_pairs = deque(maxlen=PAIRS)

            def pair_wrapper(self, pair):
                inherited = super().pair_wrapper(pair)

                def capture(native, checked, reference, policy, mode, order, score, floor):
                    if policy is not self.recipe_actor:
                        self.recipe_actor = policy
                        self.recipe_pairs.clear()
                    actor = getattr(policy, 'base', None)
                    if mode != self.capability.catalogue.ordinary or not isinstance(actor, recipes.RecipePolicy):
                        return inherited(native, checked, reference, policy, mode, order, score, floor)
                    result, authenticated = receipt.reference_history(inherited, native, checked, reference, policy,
                                                                       mode, order, score, floor)
                    if authenticated is not None and result[0] is not None:
                        reference_path, _ = authenticated
                        candidate = result[0]
                        if len(candidate.trace) == len(reference_path.trace):
                            self.recipe_pairs.append((reference_path, candidate))
                            key = service.executable(policy)
                            self.world.recipe_handoff = self.world.spent, key, actor, tuple(self.recipe_pairs)
                    return result

                return capture

        return Renewal

    return factory


class Attempt(service.Attempt):
    def __init__(self):
        super().__init__(True)
        self.accepted_recipe = None
        self.handoffs = []

    def admitted(self, learner, candidate, proof, ordinary, floor):
        super().admitted(learner, candidate, proof, ordinary, floor)
        tag, mode, _ = candidate[2][0][0]
        self.accepted_recipe = candidate[2] if tag == live.TAG and mode == service.MODE else None

    def revalidate(self, trials, reference):
        evidence = getattr(trials.world, 'recipe_handoff', None)
        if evidence is None or self.accepted_recipe is None:
            return None
        del trials.world.recipe_handoff
        clock, recipe_key, actor, pairs = evidence
        if clock != trials.world.spent or recipe_key != self.accepted_recipe:
            return None
        histories = live.histories([(episode, trials.floor) for pair in pairs for episode in pair])
        if checked_chart(actor.chart, histories, reference.fallback):
            return actor
        return None

    def propose(self, trials, reference, commands, seed):
        actor = self.revalidate(trials, reference)
        if (actor is None or self.archive.commands != commands or not self.archive.fit
                or trials.available() < QUERY_CAP + binding.SCREEN):
            return super().propose(trials, reference, commands, seed)

        start, horizon = trials.world.spent, trials.span - 1
        candidates = list(permutations(actor.commands))
        Random(f'{seed}:recipe-readmission-priority').shuffle(candidates)
        candidates.sort(key=lambda order: sum(old != new for old, new in zip(actor.commands, order, strict=True)))
        tested = []
        selected = None
        event = dict(start=start, probe_count=0, nominated=False, screened=False)
        self.handoffs.append(event)
        for order in candidates[:QUERY_CAP]:
            candidate = live.DeadlineController(recipes.RecipePolicy(actor.chart, order, reference.fallback))
            sample = trials.sample(candidate, 'readmitted_recipe_goal_probe')
            if sample is None:
                return (), 'binding_scope_unverified'
            history, = live.histories((sample,))
            tested.append(history)
            event['probe_count'] += 1
            if sample[1] >= trials.floor + STRONG_RETURN * (1.0 - trials.floor):
                selected = candidate
                break
        if selected is None:
            with patch.object(binding, 'CURRENT', binding.CURRENT - len(tested)):
                return super().propose(trials, reference, commands, seed)

        event['nominated'] = True
        screen = trials.gather(selected, binding.SCREEN, 'observation_binding_return_screen')
        if not trials.clean or len(screen) != binding.SCREEN:
            return (), 'binding_scope_unverified'
        payout = mean(raw for _, raw in screen)
        accepted = payout >= trials.floor + binding.SCREEN_GAIN * (1.0 - trials.floor)
        event['screened'] = accepted
        if not accepted:
            return (), 'group_screen_declined'

        rules = service.executable(selected)
        fit = return_model.fit_returns(tuple(tested), commands, return_model.HISTORY, horizon)
        self.pending = rules, Archive(tuple(tested), fit, commands)
        self.events.append(dict(start=start, source=False, mode='group_framed', accepted=True,
                                binding=True, matches=0, charge=trials.world.spent - start,
                                measured=(('group_framed', payout),), coherent=False, quota=0,
                                ordered=False, ordered_queries=0, ordered_survivors=None, ordered_nomination=False,
                                fit_positive=sum(raw > trials.floor for _, _, raw in tested),
                                followup_positive=sum(raw > trials.floor for _, _, raw in tested),
                                framed='additive_recipe', framed_queries=len(tested), framed_nomination=True,
                                framed_positive_candidates=1, recipe_nomination=True, recipe_handoff=True))
        return rules, 'group_screen_group_framed'


def collect(identity, arm):
    if arm == BASE:
        return service.collect(disclosed, identity, BASE, NAMESPACE)
    method = Attempt()
    with (patch.object(service.frame.parents, 'restore', service.restore), patch.object(live, 'fit', service.checked_fit),
          patch.object(spacing, 'monitor', monitor)):
        header, trace = service.frame.parents.collect(disclosed, identity, HANDOFF, method=method, namespace=NAMESPACE)
    trace['recipe_handoffs'] = method.handoffs
    return header, trace


def compare(identity):
    family, law, draw = identity
    matched, rows = None, []
    for arm in (BASE, HANDOFF):
        header, trace = collect(identity, arm)
        if matched is not None and header != matched:
            raise ValueError('both recipe services must share edit and assessment clocks')
        matched = header
        switch = header['switch']
        approval = min((trial['finish'] for trial in trace['trials'] if trial['approval'] and trial['start'] >= switch), default=None)
        attempts = [event for event in trace.get('recipe_handoffs', ()) if event['start'] >= switch]
        rows.append(dict(family=family, law=law, draw=draw, arm=arm, offers=len(attempts),
                         fresh_probes=sum(event['probe_count'] for event in attempts),
                         screened=sum(event['screened'] for event in attempts),
                         first_fresh_delay=None if approval is None else approval - switch,
                         raw=trace['any_raw_loss'], paid=trace['paid_loss'], scope=trace['scope_failure'],
                         **{phase: score['gain'] for phase, score in trace['scores'].items()}))
    return rows


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--draw', type=int, action='append')
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--workers', type=int, default=4)
    options = cli.parse_args()
    draws = options.draw or (ENGINEERING,)
    roster = ((ENGRAVE, law, draw) for draw in draws for law in disclosed.regimes(ENGRAVE))
    with ProcessPoolExecutor(max_workers=options.workers) as pool:
        write_csv(options.output, [row for result in pool.map(compare, roster) for row in result])
