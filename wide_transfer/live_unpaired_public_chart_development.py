"""Test unpaired recoding repair inside the original protected fitting budget."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import astuple
from importlib import import_module
from itertools import product
from pathlib import Path
from unittest.mock import patch

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import live_ordinary_readout_credit_development as base
from wide_transfer import unpaired_public_chart_development as model


CONTROL, CHART = ARMS = base.FACTORED, 'live_unpaired_public_chart'
MODE = 'unpaired_ordinary_numeric_chart'
NAMESPACE = 'engineering-live-unpaired-public-chart'
DRAWS = range(2308470, 2308478)
LAWS = 'stationary', 'dynamics', 'objective', 'observation', 'actions', 'aliased', 'misdirected'
live, service, proposals = base.live, base.service, base.proposals
pulse = model.pulse


def nominate_chart(history, commands, lags):
    split = 3 * len(history) // 4
    fit, held = (pulse.evidence(records, commands) for records in (history[:split], history[split:]))
    if fit is None or held is None:
        return None
    votes = [model.context_differences(history[:split], commands, lag) for lag in lags]
    hypotheses, _ = model.shortlist(votes, len(commands), int(fit[0].max()))
    if not hypotheses:
        return None
    chart, verified, _, _ = pulse.choose_hypothesis(fit, held, hypotheses)
    return chart if verified else None


def executable(candidate):
    actor = candidate.base
    if not isinstance(actor, pulse.RecodedPolicy):
        return base.executable(candidate)
    payload = (astuple(actor.chart), actor.geometry.fields, tuple(actor.geometry.tags),
               tuple(map(tuple, actor.weights.tolist())), actor.commands)
    return (((live.TAG, MODE, payload), ()),)


def restore(underlying, reference, horizon, rules, *, evidence=False):
    tag, mode, payload = rules[0][0]
    if tag != live.TAG or mode != MODE:
        return base.restore(underlying, reference, horizon, rules, evidence=evidence)
    (modulus, inverse, origin, lower, divider, width, labels), fields, tags, weights, commands = payload
    chart = pulse.Chart(modulus, inverse, origin, lower, divider, width, tuple(labels))
    layout = base.Geometry(tuple(map(tuple, fields)), tags=tuple(tags))
    return live.DeadlineController(pulse.RecodedPolicy(chart, layout, np.asarray(weights), tuple(commands), reference.fallback))


class Attempt(base.prior.Attempt):
    def __init__(self, lags):
        super().__init__()
        self.lags = lags

    def propose(self, trials, reference, commands, seed):
        original, start = proposals.propose, len(self.events)
        found, calibrated = None, False

        def candidates(history, allowed, reference_policy, horizon, floor, child_seed):
            nonlocal found, calibrated
            bank, status = original(history, allowed, reference_policy, horizon, floor, child_seed)
            if any(name.startswith('group_') for name in bank):
                return bank, status
            fallback = reference_policy.fallback
            layout = base.select_layout(history, allowed, fallback)
            if layout is not None:
                weights, _ = base.ordinary.credit.fit_factored(history, layout, None, allowed, horizon)
                found = base.Policy(layout, weights, allowed, fallback)
            elif (chart := nominate_chart(history, allowed, self.lags)) is not None:
                calibrated = True
                found = pulse.fit_actor(chart, history, allowed, fallback, horizon)
            if found is not None:
                bank[base.NAME] = live.DeadlineController(found)
            return bank, status

        with patch.object(proposals, 'propose', candidates), patch.object(service, 'executable', executable):
            program, route = super().propose(trials, reference, commands, seed)
        if len(self.events) > start:
            event = self.events[-1]
            event['chart_verified'] = calibrated
            if found is not None:
                event['numeric_screen'] = any(name == base.NAME for name, _ in event['measured'])
                event['numeric_nomination'] = bool(program and program[0][0][1] in (base.MODE, MODE))
                event['chart_nomination'] = bool(program and program[0][0][1] == MODE)
        return program, route


def collect(panel, identity, arm, namespace=NAMESPACE, lags=model.LAGS):
    if arm == CONTROL:
        return base.collect(panel, identity, base.FACTORED, namespace)
    method = Attempt(lags)
    with patch.object(service.frame.parents, 'restore', restore), patch.object(live, 'fit', service.checked_fit):
        header, trace = service.frame.parents.collect(panel, identity, arm, method=method, namespace=namespace)
    if not trace.get('refused'):
        trace['recipe_excitation'] = method.excitation
    return header, trace


def evaluate(case):
    module, identity = case
    panel = import_module(module)
    header, control = collect(panel, identity, CONTROL)
    match, decoded = collect(panel, identity, CHART)
    if header != match:
        raise ValueError('compare the same concealed edit, scope and assessment contexts')
    result = dict(header, arms={CONTROL: control, CHART: decoded})
    rows = service.trace_receipts(result)
    for record in rows:
        if record['refused']:
            continue
        trace = result['arms'][record['arm']]
        offers = [event for event in trace['binding_events'] if event.get('chart_nomination')]
        repair_starts = {event['start'] for event in offers if event['start'] >= result['switch']}
        repaired = [trial for trial in trace['trials'] if trial['start'] in repair_starts and
                    trial['approval'] and trial['repair_challenges']]
        record.update(verified_charts=sum(bool(event.get('chart_verified')) for event in trace['binding_events']),
                      chart_offers=len(offers), fresh_charts=len(repaired), cumulative=trace['cumulative_gain'],
                      earliest_chart=min((trial['finish'] - result['switch'] for trial in repaired), default=None),
                      chart_active_final=bool(repaired and trace['scores']['final']['active'] and
                                              max(trial['finish'] for trial in repaired) == max(
                                                  trial['finish'] for trial in trace['trials'] if trial['approval'])))
    return rows


def cases(draws):
    readouts = pulse.readouts
    for family, law, draw in product((readouts.CONVEYOR, readouts.TRAP), LAWS, draws):
        yield readouts.FAMILIES[family].__name__, (family, law, draw)
    for family, law, draw in product((readouts.FERMENTER, readouts.PASSAGE), ('observation', 'dynamics'), draws):
        yield readouts.FAMILIES[family].__name__, (family, law, draw)
    refusal = pulse.model.previous.disclosed
    for law in refusal.regimes(refusal.REFUSAL):
        yield refusal.__name__, (refusal.REFUSAL, law, draws[0])


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--workers', type=int, default=4)
    cli.add_argument('--smoke', action='store_true')
    args = cli.parse_args()
    roster = cases(DRAWS[:1] if args.smoke else DRAWS)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for rows in pool.map(evaluate, roster) for row in rows])
