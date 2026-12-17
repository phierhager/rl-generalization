"""Test archived credit when both the original and repaired readings need digit rearrangement."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean
from types import SimpleNamespace
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import cost_matched_numeric_chart_transport_development as costed
from wide_transfer import promoted_command_field_development as coordinates


prior, build, credit = coordinates.prior, coordinates.build, coordinates.credit
ORIGINAL, FRESH, ARCHIVE, KNOWN = ARMS = (
    'existing_chart_fit', 'fresh_promoted_fit', 'screened_promoted_archive', 'supplied_archive_alignment')
DRAWS = range(2310460, 2310468)
OLD, FIT, SCREEN, ASSESS = 32, (16, 32), 3, 16
MODULUS = 1_000_003


def raw_actor(histories, commands, fallback, horizon):
    fitted, weights = credit.returns.fit_returns(histories, commands, credit.returns.HISTORY, horizon)
    return credit.returns.HistoryPolicy(fitted, weights, commands, fallback, credit.returns.HISTORY)


def realign(chart, binding, word):
    observed = chart.decode(word)
    if observed is None:
        return None
    numerator, denominator, offset = binding
    return observed*numerator//denominator+offset


def evaluate(case):
    family, draw = case
    panel, law = prior.FAMILIES[family], 'stationary'
    task = panel.TASKS[family]
    moved = coordinates.MovedField(coordinates.STRIDES[family])
    seed = f'development-promoted-archive:{family}:{draw}'
    randomness = Random(f'{seed}:new-chart')
    slope, shift = randomness.randrange(13, 213), randomness.randrange(MODULUS)
    inverse = pow(slope, -1, MODULUS)
    observe = task.observe

    def prior_reading(world, regime, active):
        return moved.apply(observe(world, regime, active))

    def new_reading(world, regime, active):
        return (slope*prior_reading(world, regime, active) + shift) % MODULUS

    def original_coordinate(word):
        return (word-shift)*inverse % MODULUS

    with patch.object(task, 'observe', prior_reading):
        old, archive_charge = credit.protected_scout(panel, (family, law, draw), f'{seed}:old', count=OLD,
                                                     with_witness=False)
    history, commands, fallback, horizon, _, _ = old
    old_digit = coordinates.echo(history, commands, fallback)
    actor = coordinates.promote(old_digit, history, commands, horizon, fallback) if old_digit is not None else None
    exactly_aligned = None if actor is None else coordinates.Decoded(actor, original_coordinate)
    stale = build.pulse.evidence(history, commands)
    source_echo = None
    if old_digit is not None and stale is not None:
        width, step = old_digit
        source_echo = prior.echo_field(SimpleNamespace(fields=((width,step,0),)), *stale, len(commands))
    floor = panel.FAMILIES[family].baseline
    span = panel.ceiling(family, law) - floor
    rows = []
    with patch.object(task, 'observe', new_reading):
        newly, _ = credit.protected_scout(panel, (family, law, draw), f'{seed}:new', count=FIT[-1], with_witness=False)
        tape, allowed, retreat, duration, _, charges = newly
        if (commands, fallback, horizon) != (allowed, retreat, duration):
            raise ValueError('changing a public encoding must preserve the scope command and time interface')

        def review(policy, label, count):
            outcomes, charge = build.pulse.review.probe(panel, family, law, f'{seed}:{label}', policy, count)
            loss = any(paid < floor for _, _, paid in outcomes)
            return mean(paid for _, _, paid in outcomes), charge, loss, outcomes

        for budget in FIT:
            source = tape[:budget]
            chart = build.nominate_chart(source, commands, build.model.LAGS)
            target = build.pulse.evidence(source, commands)
            original = build.pulse.fit_actor(chart, source, commands, fallback, horizon) if chart is not None else None
            if original is None:
                original = raw_actor(source, commands, fallback, horizon)
            baseline = original
            bindings = ()
            if chart is not None:
                decoded = [(tuple(chart.decode(coordinates.readout.unwrap(word)) for word in words), actions, paid)
                           for words, actions, paid in source]
                if all(word is not None and word >= 0 for words, actions, _ in decoded for word in words[:len(actions)]):
                    fresh = coordinates.promote((chart.width, chart.divider), decoded, commands, horizon, fallback)
                    baseline = coordinates.Decoded(fresh, chart.decode)
                if actor is not None and source_echo is not None and target is not None:
                    bindings = prior.align(chart, stale, target, source_echo, len(commands), costed.ALIGN_LIMIT)
            selected, nominated, fresh_cost, archive_cost = baseline, False, 0, 0
            if bindings:
                def adapt(word):
                    return realign(chart, bindings[0][1:], word)

                transported = coordinates.Decoded(actor, adapt)
                fresh_payoff, first_charge, fresh_loss, _ = review(baseline, 'screen-0', SCREEN)
                _, last_fresh_charge, last_fresh_loss, _ = review(baseline, 'screen-1', SCREEN)
                reused_payoff, last_archive_charge, archive_loss, _ = review(transported, 'screen-1', SCREEN)
                fresh_cost, archive_cost = first_charge+last_fresh_charge, first_charge+last_archive_charge
                nominated = reused_payoff >= fresh_payoff + prior.SCREEN_MARGIN*span and not any(
                    (fresh_loss, last_fresh_loss, archive_loss))
                if nominated:
                    selected = transported
            known = baseline if exactly_aligned is None else exactly_aligned
            policies = original, baseline, selected, known
            for arm, policy, charge in zip(ARMS, policies, (0, fresh_cost, archive_cost, 0), strict=True):
                value, assess_charge, loss, assessed = review(policy, 'assessment', ASSESS)
                alignment, decisions = None, None
                if bindings:
                    states = [(coordinates.readout.unwrap(word), horizon-age) for stream, actions, _ in assessed
                              for age, word in enumerate(stream[:len(actions)])]
                    alignment = mean(adapt(word) == original_coordinate(word) for word, _ in states)
                    decisions = mean(transported.action(transported.start(word), remaining) ==
                                     exactly_aligned.action(exactly_aligned.start(word), remaining)
                                     for word, remaining in states)
                rows.append(dict(family=family, draw=draw, fit=budget, arm=arm, chart=chart is not None,
                                 initial_verified_digit=old_digit is not None, alignment=bool(bindings),
                                 alignment_agreement=alignment, archived_action_agreement=decisions,
                                 archive_selected=nominated and arm==ARCHIVE, gain=(value-floor)/span,
                                 fitting_charge=sum(charges[:budget]), archive_charge=archive_charge,
                                 screen_charge=charge, assessment_charge=assess_charge, loss=loss))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    roster = product(coordinates.STRIDES, DRAWS[:1] if args.smoke else DRAWS)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for group in pool.map(evaluate, roster) for row in group])
