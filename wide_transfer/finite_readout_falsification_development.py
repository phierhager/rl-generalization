"""Stress a checked chart with observation rules that agree on every audited reading."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer import unpaired_public_chart_development as unpaired


pulse = unpaired.pulse
prior = pulse.model.previous
DRAWS = range(2308500, 2308512)
CASES = ((prior.FROST, 'dynamics'), (prior.DELTA, 'dynamics'),
         (pulse.readouts.CONVEYOR, 'observation'), (pulse.readouts.TRAP, 'observation'))
REVIEW, ASSESS = 4, 24


def vocabulary(histories):
    return {pulse.readouts.unwrap(word) for words, _, _ in histories for word in words}


class Alternative(pulse.model.previous.live.Policy):
    def __init__(self, base, logged):
        super().__init__(base.geometry, base.weights, base.commands, base.fallback)
        self.base, self.logged = base, logged
        self.by_echo = {}
        for word in logged:
            decoded = base.start(word)
            if self.geometry.features(decoded) is not None:
                echo = self.geometry.separate(decoded)[2]
                self.by_echo[echo] = min(decoded, self.by_echo.get(echo, decoded))

    def start(self, observation):
        raw = pulse.readouts.unwrap(observation)
        decoded = self.base.start(observation)
        if raw in self.logged or self.geometry.features(decoded) is None:
            return decoded
        return self.by_echo.get(self.geometry.separate(decoded)[2], decoded)


def evaluate(item):
    (family, law), draw = item
    identity, seed = (family, law, draw), f'engineering-finite-readout-falsification:{family}:{law}:{draw}'
    panel = pulse.readouts.FAMILIES.get(family, prior.disclosed)
    credit = pulse.model.CREDIT.ordinary.credit
    (train, commands, fallback, horizon, _, _), train_charge = credit.protected_scout(
        panel, identity, f'{seed}:fitting', count=pulse.FIT, with_witness=False)
    (check, _, _, _, _, _), check_charge = credit.protected_scout(
        panel, identity, f'{seed}:checking', count=pulse.VALIDATE, with_witness=False)
    actor = pulse.fit_actor(None, train, commands, fallback, horizon)
    if actor is None:
        fit, held = pulse.evidence(train, commands), pulse.evidence(check, commands)
        if fit is not None:
            votes = [unpaired.context_differences(train, commands, lag) for lag in unpaired.LAGS]
            fits, _ = unpaired.shortlist(votes, len(commands), int(fit[0].max()))
            if fits:
                chart, verified, _, _ = pulse.choose_hypothesis(fit, held, fits)
                if verified:
                    actor = pulse.fit_actor(chart, train, commands, fallback, horizon)
    common = dict(family=family, law=law, draw=draw, fit_charge=train_charge, check_charge=check_charge)
    if actor is None:
        return [dict(common, arm=arm, fitted=False) for arm in ('clean', 'no_review', 'random', 'candidate')]
    logger = credit.returns.feedback.Uniform(commands, fallback, f'{seed}:review-commands')
    candidate, candidate_charge = pulse.review.probe(panel, family, law, f'{seed}:review', actor, REVIEW)
    random, random_charge = pulse.review.probe(panel, family, law, f'{seed}:review', logger, REVIEW)
    if random_charge != candidate_charge:
        raise ValueError('review arms must spend the same number of interactions')
    logged = vocabulary(train + check)
    models = (('clean', actor, (), 0), ('no_review', Alternative(actor, logged), (), 0),
              ('random', Alternative(actor, logged | vocabulary(random)), random, random_charge),
              ('candidate', Alternative(actor, logged | vocabulary(candidate)), candidate, candidate_charge))
    floor, span = panel.FAMILIES[family].baseline, panel.ceiling(family, law) - panel.FAMILIES[family].baseline
    rows = []
    for arm, experimental, review, review_charge in models:
        original = logged | vocabulary(review)
        if any(experimental.start(word) != actor.start(word) for word in original):
            raise ValueError('the alternate reading must preserve every available observation')
        outcomes, _ = pulse.review.probe(panel, family, law, f'{seed}:assessment', experimental, ASSESS)
        changes, visits = 0, 0
        for observations, actions, _ in outcomes:
            for observation, command in zip(observations, actions):
                if command in commands:
                    changes += experimental.start(observation) != actor.start(observation)
                    visits += 1
        rows.append(dict(common, arm=arm, fitted=True, review_charge=review_charge,
                         new_logged=len(original - logged), altered_requests=changes, requests=visits,
                         gain=(mean(paid for _, _, paid in outcomes) - floor) / span))
    return rows


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--workers', type=int, default=4)
    cli.add_argument('--smoke', action='store_true')
    args = cli.parse_args()
    roster = product(CASES, DRAWS[:1] if args.smoke else DRAWS)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for results in pool.map(evaluate, roster) for row in results])
