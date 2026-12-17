"""Try carrying a checked decision fit through independently identified readout coordinates."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from itertools import product
from pathlib import Path
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import live_numeric_transition_pressure_external as earlier
from wide_transfer import live_unpaired_public_chart_development as build
from wide_transfer.live_numeric_transition_pressure_external_tasks import CARRIER, SHUNT


pulse, unpaired = build.pulse, build.model
DRAWS = range(2309920, 2309932)
FIT, SCREEN, LIMIT = (16, 32, 48), 3, 65_536
SCREEN_MARGIN = .02
FAMILIES = {CARRIER: earlier, SHUNT: earlier,
            pulse.readouts.CONVEYOR: pulse.readouts.FAMILIES[pulse.readouts.CONVEYOR],
            pulse.readouts.TRAP: pulse.readouts.FAMILIES[pulse.readouts.TRAP]}


def echo_field(geometry, readings, assigned, command_count):
    likelihood = []
    for width, stride, phase in geometry.fields:
        digits = (readings // stride - phase) % width
        labels = [set(digits[assigned == index]) for index in range(command_count)]
        if all(len(values) == 1 for values in labels):
            echo = tuple(next(iter(values)) for values in labels)
            if len(set(echo)) >= 2:
                likelihood.append((width, stride, phase, np.asarray(echo)))
    return likelihood[0] if likelihood else None


def histogram(rows, commands, command_count):
    origin, width = int(rows.min()), int(np.ptp(rows)) + 1
    counts = np.zeros((command_count, width))
    np.add.at(counts, (commands, rows - origin), 1.)
    total = counts.sum(axis=1, keepdims=True)
    return np.sqrt(counts / np.maximum(total, 1.)), origin


def align(chart, source, target, old_echo, command_count, limit=LIMIT):
    width, stride, phase, expected = old_echo
    old_words, old_commands = source
    new_words, new_commands = target
    decoded = (new_words * chart.inverse - chart.origin) % chart.modulus - chart.lower
    if np.ptp(old_words) >= limit:
        return ()
    archived, start = histogram(old_words, old_commands, command_count)
    options = []
    scales = {ratio for sign in (1, -1) for ratio in (Fraction(sign), Fraction(sign * stride, chart.divider))}
    for ratio in sorted(scales):
        if np.ptp(decoded) * abs(ratio) >= limit:
            continue
        numerator, denominator = ratio.numerator, ratio.denominator
        scaled = decoded * numerator
        if np.unique(scaled % denominator).size != 1:
            continue
        rebased = scaled // denominator
        current, origin = histogram(rebased, new_commands, command_count)
        size = archived.shape[1] + current.shape[1] - 1
        fast = 1 << (size - 1).bit_length()
        overlap = np.fft.irfft(np.sum(np.fft.rfft(archived, fast) *
                                     np.fft.rfft(current[:, ::-1], fast), axis=0), fast)[:size]
        intercept = start - origin - current.shape[1] + 1
        anchors = np.linspace(0, len(rebased) - 1, min(len(rebased), 32), dtype=int)
        offsets = np.arange(size) + intercept
        viable = np.all(((rebased[anchors] + offsets[:, None]) // stride - phase) % width
                        == expected[new_commands[anchors]], axis=1)
        winners = np.flatnonzero(viable)
        ranked = winners[np.argsort(-overlap[winners], kind='stable')]
        checked = []
        for index in ranked:
            offset = int(index + intercept)
            digits = ((rebased + offset) // stride - phase) % width
            if np.array_equal(digits, expected[new_commands]):
                checked.append((float(overlap[index]), numerator, denominator, offset))
                if len(checked) == 2:
                    break
        options.extend(checked)
    return tuple(sorted(options, key=lambda best: (-best[0], best[1], best[3]))[:2])


class Rebound(build.base.Policy):
    def __init__(self, actor, chart, binding):
        super().__init__(actor.geometry, actor.weights, actor.commands, actor.fallback)
        self.chart, (self.numerator, self.denominator, self.offset) = chart, binding

    def start(self, observation):
        decoded = self.chart.decode(super().start(observation))
        if decoded is not None:
            return decoded * self.numerator // self.denominator + self.offset
        return None


def evaluate(case):
    family, draw = case
    panel, seed = FAMILIES[family], f'engineering-archived-numeric-chart:{family}:{draw}'
    scout = pulse.model.CREDIT.ordinary.credit.protected_scout
    (old, commands, fallback, horizon, _, _), archive_charge = scout(panel, (family, 'stationary', draw),
                                                                   f'{seed}:archive', count=FIT[-1], with_witness=False)
    old_actor = pulse.fit_actor(None, old, commands, fallback, horizon)
    stale = pulse.evidence(old, commands)
    echo = echo_field(old_actor.geometry, *stale, len(commands)) if old_actor and stale is not None else None
    (new, _, _, _, _, fitting_charge), _ = scout(panel, (family, 'observation', draw),
                                                f'{seed}:current', count=FIT[-1], with_witness=False)
    floor, span = panel.FAMILIES[family].baseline, panel.ceiling(family, 'observation') - panel.FAMILIES[family].baseline

    def results(policy, stage, count):
        if policy is None:
            return (), 0
        histories, charge = pulse.review.probe(panel, family, 'observation', f'{seed}:{stage}', policy, count)
        return tuple(paid for _, _, paid in histories), charge

    rows = []
    for budget in FIT:
        source = new[:budget]
        chart = build.nominate_chart(source, commands, unpaired.LAGS)
        fresh = pulse.fit_actor(chart, source, commands, fallback, horizon) if chart is not None else None
        target = pulse.evidence(source, commands)
        bindings = align(chart, stale, target, echo, len(commands)) if all(
            entry is not None for entry in (chart, target, echo)) else ()
        transported = [Rebound(old_actor, chart, saved[1:]) for saved in bindings]
        chosen, check_charge = fresh, 0
        if transported:
            fresh_values, check_charge = results(fresh, 'screen', SCREEN)
            alternatives = [(actor, *results(actor, 'screen', SCREEN)) for actor in transported]
            check_charge += sum(item[2] for item in alternatives)
            candidate, payouts, _ = max(alternatives, key=lambda item: mean(item[1]))
            incumbent = mean(fresh_values) if fresh_values else floor
            if mean(payouts) >= incumbent + SCREEN_MARGIN * span:
                chosen = candidate
        for arm, controller in (('fresh_credit', fresh), ('screened_archive', chosen)):
            payouts, _ = results(controller, 'assessment', pulse.ASSESS)
            rows.append(dict(family=family, draw=draw, fit=budget, arm=arm, chart=chart is not None,
                             transports=len(transported), chosen_archive=isinstance(controller, Rebound),
                             archive_charge=archive_charge, current_charge=sum(fitting_charge[:budget]),
                             screen_charge=check_charge if arm == 'screened_archive' else 0,
                             gain=(mean(payouts) - floor) / span if payouts else 0.))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    roster = product(FAMILIES, DRAWS[:1] if args.smoke else DRAWS)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for group in pool.map(evaluate, roster) for row in group])
