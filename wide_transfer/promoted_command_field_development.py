"""Test numeric control after moving a readable command field to the lowest digit."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from statistics import mean
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import archived_numeric_chart_transport_development as prior
from wide_transfer import command_readout_evidence_development as readout


build, base = prior.build, prior.build.base
readouts = build.pulse.readouts
credit = base.ordinary.credit
STRIDES = {prior.SHUNT: 13**3, prior.CARRIER: 15**2*9, readouts.CONVEYOR: 121, readouts.TRAP: 6561}
DRAWS = range(2310430, 2310438)
FIT, ASSESS = 24, 16
ORDINARY, PROMOTED, KNOWN = ARMS = 'original_numeric_layout', 'promote_verified_digit', 'supplied_inverse'


@dataclass(frozen=True)
class MovedField:
    stride: int
    width: int = 4

    def apply(self, word):
        above, remainder = divmod(word, self.stride*self.width)
        digit, beneath = divmod(remainder, self.stride)
        return (above*self.stride + beneath)*self.width + digit

    def invert(self, word):
        body, digit = divmod(word, self.width)
        above, beneath = divmod(body, self.stride)
        return (above*self.width + digit)*self.stride + beneath


@dataclass(frozen=True)
class PromotedField:
    width: int
    stride: int
    inner: int

    def apply(self, word):
        if type(word) is not int or word < 0:
            return None
        above, remainder = divmod(word, self.stride*self.width)
        digit, beneath = divmod(remainder, self.stride)
        body = above*self.stride + beneath
        return digit*self.inner + body if body < self.inner else None


class Decoded:
    guards, table = {}, {}

    def __init__(self, original, mapping):
        self.original, self.mapping = original, mapping
        self.representation, self.fallback = self, original.fallback

    def start(self, observation):
        word = self.mapping(readout.unwrap(observation))
        return self.original.representation.start(word) if word is not None else None

    def advance(self, _context, _command, observation):
        return self.start(observation)

    def action(self, state, remaining, abort=False):
        return self.fallback if state is None else self.original.action(state, remaining, abort)


def ordinary_actor(histories, commands, horizon, fallback):
    geometry = base.select_layout(histories, commands, fallback)
    if geometry is not None:
        weights, _ = credit.fit_factored(histories, geometry, None, commands, horizon)
        return base.Policy(geometry, weights, commands, fallback), True
    features, weights = credit.returns.fit_returns(histories, commands, credit.returns.HISTORY, horizon)
    return credit.returns.HistoryPolicy(features, weights, commands, fallback, credit.returns.HISTORY), False


def echo(histories, commands, fallback):
    scout = readout.reads(histories[:readout.FITTING], fallback)
    training, check = (readout.tape(scout[fold::2], commands) for fold in (0, 1))
    if training is None or check is None or not training[0].size or not check[0].size:
        return None
    fits = []
    for index, _lag in enumerate(readout.LAGS):
        fields = readout.fields(training[0], training[1][:, index], len(commands), search_residue=base.SEARCH_RESIDUE)
        fits.extend((-len(set(labels)), index, step, width) for width, step, labels in fields
                    if readout.check((width, step, labels), check[0], check[1][:, index]) == 1.)
    if fits:
        _, _, step, width = min(fits)
        return width, step
    return None


def promoted_fit(geometry, histories, commands, horizon, fallback):
    width, stride = geometry
    observed = {word for words, actions, _ in histories
                for word, command in zip(words[:len(actions)], actions, strict=True) if command in commands}
    largest_block = max(observed)//(width*stride)
    inner = 1 << (((largest_block+1)*stride - 1).bit_length())
    chart = PromotedField(width, stride, inner)
    normalized = [(tuple(chart.apply(word) for word in words), actions, payout) for words, actions, payout in histories]
    representation = base.Geometry(((width,inner,0),), tuple(chart.apply(word) for word in observed))
    weights, _ = credit.fit_factored(normalized, representation, None, commands, horizon)
    return chart, base.Policy(representation, weights, commands, fallback)


def promote(geometry, histories, commands, horizon, fallback):
    chart, policy = promoted_fit(geometry, histories, commands, horizon, fallback)
    return Decoded(policy, chart.apply)


def evaluate(identity):
    family, law, draw = identity
    panel = prior.FAMILIES[family]
    task = panel.TASKS[family]
    field = MovedField(STRIDES[family])
    seed = f'development-promoted-command-field:{family}:{law}:{draw}'
    known, spent_old = credit.protected_scout(panel, identity, seed, count=FIT, with_witness=False)
    previous = task.observe

    def observe(world, regime, active):
        return field.apply(previous(world, regime, active))

    floor, span = panel.FAMILIES[family].baseline, panel.ceiling(family, law) - panel.FAMILIES[family].baseline
    actors = []
    with patch.object(task, 'observe', observe):
        moved, spent = credit.protected_scout(panel, identity, seed, count=FIT, with_witness=False)
        histories, commands, fallback, horizon, _, _ = moved
        old, expected_commands, expected_fallback, expected_horizon, _, _ = known
        if (spent != spent_old or (commands, fallback, horizon) != (expected_commands, expected_fallback, expected_horizon)
                or [(tuple(map(field.invert, words)), actions, payout) for words, actions, payout in histories] != old):
            raise ValueError('the readout change must preserve each complete fitting trajectory and observed payout')
        baseline, stable_original = ordinary_actor(histories, commands, horizon, fallback)
        status = echo(histories, commands, fallback)
        raised = baseline if status is None else promote(status, histories, commands, horizon, fallback)
        inverse, stable_known = ordinary_actor(old, commands, horizon, fallback)
        policies = baseline, raised, Decoded(inverse, field.invert) if stable_known else baseline
        for arm, policy, fitted in zip(ARMS, policies, (stable_original,status is not None,stable_known), strict=True):
            outcomes, assessed = prior.pulse.review.probe(panel, family, law, f'{seed}:assessment', policy, ASSESS)
            actors.append(dict(family=family, law=law, draw=draw, arm=arm, fitted=fitted, identified_unit_echo=status==(4,1),
                               charged=spent, assessed=assessed,
                               gain=(mean(raw for _, _, raw in outcomes)-floor)/span,
                               loss=any(raw<floor for _, _, raw in outcomes)))
    return actors


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    cases = product(STRIDES, ('stationary','dynamics','objective'), DRAWS[:1] if args.smoke else DRAWS)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for group in pool.map(evaluate, cases) for row in group])
