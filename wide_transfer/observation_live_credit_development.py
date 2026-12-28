"""Compare protected credit proposals through the existing live admission service."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from statistics import mean
from unittest.mock import patch

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import observation_binding_live_development as base
from wide_transfer import observation_payoff_binding_live_development as portfolio
from wide_transfer import observation_refit_transfer_external as disclosed
from wide_transfer import observation_reward_weighted_development as credit


NAMESPACE = 'disclosed-live-fresh-return-and-reward-weighted-credit'
ENGINEERING = 2292699
CONTROL, ARCHIVE, PRIMARY = ARMS = portfolio.FRESH, disclosed.study.PRIMARY, 'screened_reward_credit'
MODE = 'checked_reward_weighted_history'
BASE_RESTORE = portfolio.restore
binding, live, model = portfolio.binding, portfolio.live, portfolio.model
history = credit.original


def weighted_rules(data, commands, horizon):
    features, weights, _ = credit.weighted_fit(data, commands, horizon, history.fitting.COMPACT,
                                               representation=history.LongerOnsetMemory)
    words = tuple(features.readings.labels)
    payload = words, tuple(tuple(map(float, row)) for row in weights), commands
    return (((live.TAG, MODE, payload), ()),)


def restore(underlying, reference, horizon, policy, *, evidence=False):
    tag, mode, payload = policy[0][0]
    if tag != live.TAG or mode != MODE:
        return BASE_RESTORE(underlying, reference, horizon, policy, evidence=evidence)
    vocabulary, weights, commands = payload
    if not vocabulary:
        raise ValueError('a returned policy needs its fitted public vocabulary')
    # Compact history features depend on the vocabulary and horizon. Fitting outcomes are absent at execution.
    initial = (((vocabulary[0],), (), 0.),)
    features = history.LongerOnsetMemory(initial, commands, horizon, history.fitting.COMPACT, vocabulary=vocabulary)
    local = history.fitting.Policy(features, np.asarray(weights), commands, reference.fallback)
    checked = base.CheckedRoute(local, reference, features.readings, policy)
    return live.DeadlineController(checked)


class Attempt(base.Attempt):
    def __init__(self):
        super().__init__(base.COLD)

    def propose(self, trials, reference, commands, seed):
        archived = self.archive.fit and self.archive.commands == commands
        count = binding.CURRENT if archived else base.SOURCE
        if trials.available() < count + binding.SCREEN:
            return (), 'binding_budget_limited'
        start, horizon = trials.world.spent, trials.span - 1
        logger = live.DeadlineController(binding.exploration.Repeated(commands, reference.fallback, f'{seed}:binding-scout'))
        collected = tuple(live.histories(trials.gather(logger, count, 'observation_binding_scout')))
        if len(collected) != count or not trials.clean:
            return (), 'binding_scope_unverified'
        fit = model.fit_returns(collected, commands, model.HISTORY, horizon)
        candidates = {'fresh': base.rules(fit, commands)}
        if any(raw > trials.floor for _, _, raw in collected):
            candidates['credit'] = weighted_rules(collected, commands, horizon)
        schedule = list(candidates) * (binding.SCREEN // len(candidates))
        Random(f'{seed}:credit-screen').shuffle(schedule)
        actors = {mode: restore(None, reference, horizon, rule) for mode, rule in candidates.items()}
        scores = {mode: [] for mode in candidates}
        for mode in schedule:
            checked = trials.sample(actors[mode], 'observation_binding_return_screen')
            if checked is None:
                return (), 'binding_scope_unverified'
            scores[mode].append(checked[1])
        outcomes = {mode: mean(values) for mode, values in scores.items()}
        threshold = credit.ADVANTAGE * (1. - trials.floor)
        selected = 'credit' if 'credit' in outcomes and outcomes['credit'] - outcomes['fresh'] >= threshold else 'fresh'
        accepted = outcomes[selected] >= trials.floor + binding.SCREEN_GAIN * (1. - trials.floor)
        self.events.append(dict(start=start, mode=selected, accepted=accepted, source=not bool(archived),
                                binding=False, matches=0, charge=trials.world.spent-start, measured=tuple(outcomes.items())))
        if not accepted:
            return (), 'binding_screen_declined'
        proposal = candidates[selected]
        self.pending = proposal, base.Archive(collected, fit, commands)
        return proposal, f'credit_screen_{selected}'


def compare(design, identity, namespace=NAMESPACE):
    header, control = portfolio.collect(design, identity, CONTROL, namespace=namespace)
    archived_header, archive = disclosed.study.collect(design, identity, ARCHIVE, namespace)
    with patch.object(portfolio, 'restore', restore):
        paired, weighted = portfolio.collect(design, identity, PRIMARY, method=Attempt(), namespace=namespace)
    if paired != header or archived_header != header:
        raise ValueError('compare positive-gain nominations on the same change and assessment clocks')
    return dict(header, arms={CONTROL: control, ARCHIVE: archive, PRIMARY: weighted})


def evaluate(identity):
    row = compare(disclosed, identity)
    family, law, draw = identity
    result = []
    for arm, trace in row['arms'].items():
        digest = sha256(json.dumps(trace, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
        item = dict(family=family, law=law, draw=draw, arm=arm, spent=trace['spent'], refused=bool(trace.get('refused')),
                    trace_sha256=digest)
        if not item['refused']:
            scores = trace['scores']
            credit_starts = {event['start'] for event in trace['binding_events'] if event['mode'] == 'credit' and event['accepted']}
            approvals = [trial for trial in trace['trials'] if trial['route'] == live.TAG and trial['approval']
                         and trial['start'] in credit_starts]
            item.update({clock: values['gain'] for clock, values in scores.items()},
                        cumulative=trace['cumulative_gain'], credit_nominations=len(credit_starts), credit_approvals=len(approvals),
                        postedit_credit_approvals=sum(trial['start'] >= row['switch'] for trial in approvals),
                        operating_raw_loss=trace['any_raw_loss'], assessment_loss=any(value['raw_loss'] for value in scores.values()),
                        paid_loss=trace['paid_loss'], scope_failure=trace['scope_failure'])
        result.append(item)
    return result


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--draw', type=int, default=ENGINEERING)
    cli.add_argument('--workers', type=int, default=4)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    roster = ((family, law, args.draw) for family in disclosed.FAMILIES for law in disclosed.regimes(family))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for batch in pool.map(evaluate, roster) for row in batch])
