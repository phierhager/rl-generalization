"""Put the checked recipe offer behind independent live pressure and entry audits."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import checked_additive_recipe as recipes
from wide_transfer import live_action_memory_development as transport
from wide_transfer import live_action_memory_external as disclosed
from wide_transfer import observed_dynamics_service as pressure
from wide_transfer import protected_additive_recipe_development as development
from wide_transfer.history_return_contrast_development import feedback


OLD, EXPLORATION, RECIPE = ARMS = transport.WARM, 'live_independent_recipe_scout', 'live_checked_additive_recipe'
MODE = 'checked_additive_count_program'
NAMESPACE = 'engineering-live-additive-recipe'
ENGINEERING = 2300579
frame, live = transport.previous, transport.live


def restore(underlying, reference, horizon, rules, *, evidence=False):
    tag, mode, payload = rules[0][0]
    if tag != live.TAG or mode != MODE:
        return transport.restore(underlying, reference, horizon, rules, evidence=evidence)
    (idle, period, modulus, neutral, effects, counts), commands = payload
    chart = recipes.Chart(idle, period, modulus, neutral, tuple(map(tuple, effects)),
                          tuple((word, tuple(values)) for word, values in counts))
    return live.DeadlineController(recipes.RecipePolicy(chart, tuple(commands), reference.fallback))


def executable(candidate):
    actor = candidate.base
    if not isinstance(actor, recipes.RecipePolicy):
        return transport.executable(candidate)
    chart = actor.chart
    payload = (chart.idle, chart.period, chart.modulus, chart.neutral, chart.effects, chart.counts), actor.commands
    return (((live.TAG, MODE, payload), ()),)


class RecipeSearch(development.RecipeSearch):
    @property
    def queried(self):
        return self.observed


class Attempt(transport.Attempt):
    def __init__(self, use_recipe):
        super().__init__(True)
        self.use_recipe = use_recipe

    def propose(self, trials, reference, commands, seed):
        self.guided = set()
        starts = len(self.events)
        treatment = development.RECIPE if self.use_recipe else development.INDEPENDENT

        def search(candidate, programs, floor):
            if isinstance(candidate, recipes.Chart):
                return RecipeSearch(candidate, programs, floor)
            return self.search(candidate, programs, floor)

        infer = partial(development.chart_for, commands=commands, fallback=reference.fallback, arm=treatment, seed=seed)
        adapter = SimpleNamespace(infer=infer, bank=development.bank, Search=search, Controller=development.controller)
        with (patch.multiple(frame, memory=adapter, executable=executable),
              patch.object(frame.previous.binding.exploration, 'Repeated', feedback.Uniform)):
            policy, route = frame.Attempt.propose(self, trials, reference, commands, seed)
        if len(self.events) > starts:
            event = self.events[-1]
            event['prior_queries'] = len(self.guided)
            if policy:
                tag, mode, payload = policy[0][0]
                event['recipe_nomination'] = mode == MODE
                event['guided_nomination'] = (tag == live.TAG and mode in (transport.MODE, frame.MODE)
                                              and transport.decode(payload)[1] in self.guided)
        return policy, route


def checked_fit(learner, world, reference, capability, deadline, seed, floor, score, **options):
    offers, status, details = frame.checked_fit(learner, world, reference, capability, deadline, seed, floor, score, **options)
    if not offers or any(row[0] == 'precertification_command_pair' for row in details['source']):
        return offers, status, details
    reason = pressure.repair_challenge(world, reference, capability, deadline, seed, floor, score, details)
    if reason is None:
        return offers, status, details
    details['route'] = reason
    if reason == 'command_pair_pressure_loss':
        learner.renewal.fault_seen = True
    return (), 'mode_mismatch' if reason == 'mode_mismatch' else 'complete', details


def collect(design, identity, arm, namespace=NAMESPACE):
    if arm == OLD:
        return transport.collect(design, identity, transport.WARM, namespace)
    if arm not in ARMS:
        raise ValueError('unknown live recipe comparison arm')
    with patch.object(frame.parents, 'restore', restore), patch.object(live, 'fit', checked_fit):
        return frame.parents.collect(design, identity, arm, method=Attempt(arm == RECIPE), namespace=namespace)


def compare(design, identity, namespace=NAMESPACE):
    traces, common = {}, None
    for arm in ARMS:
        header, traces[arm] = collect(design, identity, arm, namespace)
        if common is not None and common != header:
            raise ValueError('match the environment, edit and assessment clocks across arms')
        common = header
    return dict(common, arms=traces)


def trace_receipts(row):
    common = {key: row[key] for key in ('family', 'law', 'draw', 'switch')}
    records = []
    for arm, trace in row['arms'].items():
        payload = json.dumps(trace, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
        result = dict(common, arm=arm, trace_sha256=sha256(payload).hexdigest(),
                      spent=trace['spent'], refused=bool(trace.get('refused')))
        if not result['refused']:
            fits = {event['start']: event for event in trace['binding_events'] if event.get('recipe_nomination')}
            first = min((trial['finish'] for trial in trace['trials']
                         if trial['approval'] and trial['start'] >= row['switch']), default=None)
            result.update(recipe_nominations=len(fits),
                          recipe_approvals=sum(trial['approval'] and trial['start'] in fits for trial in trace['trials']),
                          pressure_declines=sum(trial['failed_repair_challenge'] for trial in trace['trials']),
                          first_fresh_delay=None if first is None else first - row['switch'],
                          raw_loss=trace['any_raw_loss'], paid_loss=trace['paid_loss'], scope_failure=trace['scope_failure'],
                          **{phase: score['gain'] for phase, score in trace['scores'].items()})
        records.append(result)
    return records


def engineering(identity):
    return trace_receipts(compare(disclosed, identity))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--draw', type=int, default=ENGINEERING)
    cli.add_argument('--workers', type=int, default=4)
    options = cli.parse_args()
    with ProcessPoolExecutor(max_workers=options.workers) as pool:
        write_csv(options.output, [row for group in pool.map(engineering, development.roster(options.draw)) for row in group])
