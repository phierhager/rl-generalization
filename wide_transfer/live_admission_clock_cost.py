"""Calculate the best possible full-horizon entry cost under the existing audit."""

import argparse
from pathlib import Path

from confirmatory.study import write_csv
from wide_transfer import coherent_event_transfer_external as previous
from wide_transfer import coherent_window_transfer_external as held_out
from wide_transfer import live_terminal_repair_study as clocks
from wide_transfer import sequential_readout_entry as entry
from wide_transfer import variable_history_transfer_external as older
from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.reset_receipt_development import authenticated_reset
from wide_transfer.transport_learner import CheckedTrials


CASES = ((previous, previous.tasks.RECEIVER), (older, older.tasks.TELEMETRY),
         *((held_out, family) for family in held_out.NOMINATIONS))


def entry_cost(design, family):
    specification = design.FAMILIES[family]
    world = design.Episodes(family, 'stationary', 0, f'full-horizon-entry-floor:{family}')
    try:
        cap = world.pressure_capability()
        modes = entry.admission.pressures(cap)
        actor = DeadlineController(design.witness(world, 'stationary'))
        checked = CheckedTrials(EvidenceEpisodes(world, world.read_before_action))
        _, raw, span, verified = authenticated_reset(world, checked, actor, cap.catalogue.ordinary,
                                                      specification.baseline, lambda _: world.raw)
        if not verified or raw < specification.baseline:
            raise ValueError('the witnessed complete reset must be protected and authenticated')
    finally:
        world.close()
    ceiling = design.ceiling(family, 'stationary')
    fastest = next(count for count in range(1, entry.GAIN_RESERVE + 1)
                   if entry.gain_lower([ceiling] * count, specification.baseline) > 0.)
    pressure = (len(modes) - 1) * clocks.STRESS
    lower = span * (pressure + fastest)
    return dict(family=family, horizon=specification.horizon, complete_reset_charge=span, ordinary_ceiling_trials=fastest,
                pressure_trials=pressure, full_horizon_charge=lower,
                early_clock_min=clocks.EARLY[0], early_clock_max=clocks.EARLY[1],
                earliest_remaining_for_detection_and_fit=clocks.EARLY[0] - lower)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    write_csv(args.output, [entry_cost(design, family) for design, family in CASES])
