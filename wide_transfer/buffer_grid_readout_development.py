"""Measure grid readout discovery on raw protected histories from disclosed families."""

import argparse
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import write_json
from wide_transfer import buffer_bounded_effects_development as data
from wide_transfer import checked_grid_effects as effects
from wide_transfer import checked_grid_readout as readout
from wide_transfer import live_local_scope_transfer_external as packet
from wide_transfer import live_replicated_scope_transfer_external as thermal


def raw(word):
    return word


def compare(source, independent):
    learned = readout.identify(source)
    if learned is None:
        return dict(admitted=False)
    chart, model, (resolved, reveals) = learned
    validation = readout.confidence_checks(chart, model, independent)
    same_coordinates = all(chart.decode(word) == data.decode(word) for words, _ in independent for word in words)
    result = dict(admitted=True, coordinates_agree=same_coordinates, size=chart.size, contexts=chart.contexts,
                  unit=chart.unit, origin=chart.origin, exact_validation_forecasts=resolved, validation_reveals=reveals,
                  assessment_forecasts=validation, fit_interactions=sum(len(commands) + 1 for _, commands in source))
    if same_coordinates:
        decoded = [(tuple(map(chart.decode, words)), commands) for words, commands in source]
        seen = {(context, action, before) for (context, action), records in effects.revealed_edges(decoded).items()
                for before, _ in records}
        held = [(tuple(map(chart.decode, words)), commands) for words, commands in independent]
        result.update(data.assess(model, held, seen))
    return result


def control(panel, family, law):
    seed = f'disclosed-grid-readout-controls:{family}:{law}'

    def scout(_, commands, fallback):
        return data.guards.exploration.Repeated(commands, fallback, seed)

    with patch.object(data.guards.prior, 'panel', panel):
        (episodes, _, _), _ = data.guards.prior.collect(family, law, seed, data.ASSESS, scout)
    admitted = readout.identify([(words, pressed) for words, pressed, _ in episodes]) is not None
    return dict(family=family, law=law, fitting_resets=len(episodes), admitted=admitted)


def run():
    fit, _, _ = data.collect(data.BUDGETS[-1], 'fit', decoder=raw)
    independent, _, cost = data.collect(data.ASSESS, 'validation', decoder=raw)
    records = [dict(fitting_resets=n, assessment_resets=data.ASSESS, assessment_interactions=cost, **compare(fit[:n], independent))
               for n in data.BUDGETS]
    controls = [control(packet, packet.tasks.CHANNEL, 'observation'), control(thermal, thermal.tasks.SNAP, 'dynamics')]
    return dict(fits=records, comparisons=controls)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, required=True)
    write_json(cli.parse_args().output, run())
