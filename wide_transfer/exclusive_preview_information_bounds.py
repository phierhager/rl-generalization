"""Compute what the new observations identify under explicit information restrictions."""

import argparse
from pathlib import Path

from confirmatory.study import write_csv
from wide_transfer.adaptive_history_planning import PLANNED_PRESSURE_REPEATS
from wide_transfer.causal_timing_information_bounds import queue_credit
from wide_transfer.combined_external_panel import capability
from wide_transfer.exclusive_preview_external_tasks import NOMINATIONS, TASKS, diagnostic_drift, diagnostic_error, track_step
from wide_transfer.guarded_transfer import OPERATIONAL
from wide_transfer.recurrent_context_transfer_evaluation import EARLY_WINDOW
from wide_transfer.recurrent_option_learning import pressures
from wide_transfer.scope_monitor_tasks import FAST, KEEP, REVERSE, SECURE


POLL_COUNT = 10
MEAN_SIGNAL_VALUE = .9875


def correct_after_reports(polls, drift, error, mass=(1/3, 1/3, 1/3)):
    """Sum posterior maxima weighted by the probability of each report history."""
    if polls == 0:
        return max(mass)
    total = sum(mass)
    predictive = tuple((1 - drift) * amount + drift * (total - amount) / 2 for amount in mass)
    return sum(correct_after_reports(polls - 1, drift, error,
                                     tuple(amount * (1 - error if report == state else error / 2)
                                           for state, amount in enumerate(predictive)))
               for report in range(3))


def state_tracking_choice(velocity, revised=False):
    position = target = .76

    def cost(command):
        next_position, speed = track_step(position, velocity, command, revised)
        return (next_position + .45*speed - target) ** 2 + .09*speed**2

    return min((KEEP, FAST, SECURE, REVERSE), key=cost)


def evidence():
    for revised in (False, True):
        name = 'edited_sensor' if revised else 'nominal_sensor'
        drift, error = diagnostic_drift(revised), diagnostic_error(revised)
        full = correct_after_reports(POLL_COUNT, drift, error)
        latest = 1 - error
        yield dict(fixture=name, quantity='latest_report_raw_gain', value=MEAN_SIGNAL_VALUE * queue_credit(latest, latest))
        yield dict(fixture=name, quantity='filtered_reports_raw_gain', value=MEAN_SIGNAL_VALUE * queue_credit(full, full))
        yield dict(fixture=name, quantity='filtered_commit_accuracy', value=full)
        for lag in (1, 2):
            correlation = (1 - 1.5*error)**2 * (1 - 1.5*drift)**lag
            yield dict(fixture=name, quantity=f'contrast_correlation_lag_{lag}', value=correlation)
    for velocity in (-.17, .17):
        yield dict(fixture='identical_slider_and_target_words', quantity=f'preferred_command_at_velocity_{velocity}',
                   value=state_tracking_choice(velocity))
    masks = (0b1001, 0b0011, 0b0110, 0b1100)
    for index, other in ((0, 1), (1, 2), (2, 3), (3, 0), (0, 2), (1, 3)):
        yield dict(fixture='four_hyperedge_cycle', quantity=f'overlap_{index}_{other}',
                   value=int(bool(masks[index] & masks[other])))
    for family in NOMINATIONS:
        task = TASKS[family]
        pressure_modes = len(pressures(capability(task))) - 1
        charge = task.horizon * pressure_modes * PLANNED_PRESSURE_REPEATS
        yield dict(fixture=family, quantity='full_duration_pressure_charge', value=charge)
        yield dict(fixture=family, quantity='early_gain_ceiling_pressure_only',
                   value=OPERATIONAL * max(0., 1. - charge / EARLY_WINDOW))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    write_csv(args.output, list(evidence()))
