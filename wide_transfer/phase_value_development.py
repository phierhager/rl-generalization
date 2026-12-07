"""Check whether episode phase is needed before composing logged transitions."""

import argparse
from itertools import product
from pathlib import Path
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from online_study.learning import Controller, Representation
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.learned_readout_memory_development import DESIGNS, raw
from wide_transfer.neighbour_value_development import (
    MAX_DEPTH, Neighbourhood, Readout, SupportedValue, backups, make, observations, predict, training,
)
from wide_transfer.public_readout_development import PublicVector, assess
from wide_transfer.temporal_transfer_development import probe_digest


ARMS = ("observed_return", "pooled", "same_phase", "forecast_selected")
DRAWS = range(1062000, 1062008)
SHARDS = 4
ENGINEERING = 1062060
REGIMES = ("stationary", "observation")
MINIMUM_CHECK_ROWS = 32


def time_labels(trials, actions):
    labels = []
    for trial in trials:
        previous = trial.observation
        for remaining, action, result in trial.trace:
            if (action in actions and isinstance(previous, PublicVector)
                    and isinstance(result.observation, PublicVector)):
                labels.append(remaining)
            previous = result.observation
    return np.asarray(labels, dtype=int)


def factual_forecast(model, locations, action_indices, terminal, gain):
    indices, weights = model.queries(locations)
    rows = np.arange(len(action_indices))
    local_indices, local_weights = indices[action_indices, rows], weights[action_indices, rows]
    estimates = np.c_[(local_weights * terminal[local_indices]).sum(axis=1),
                      (local_weights * gain[local_indices]).sum(axis=1)]
    return estimates, local_weights.sum(axis=1) > 0


def checks(archive, geometry, phases, actions):
    action_indices = np.searchsorted(actions, archive.commands)
    observed = np.c_[archive.terminal, archive.gain]
    rows = []
    for fold in (0, 1):
        held = archive.trials % 2 == fold
        fit = ~held
        pool = Neighbourhood(geometry, archive.commands, archive.trials, fit, actions, 1)
        pooled_losses, phase_losses = [], []
        for stage in np.unique(phases):
            matched = phases == stage
            tested = held & matched
            if not tested.any():
                continue
            layered = Neighbourhood(geometry, archive.commands, archive.trials, fit & matched, actions, 1)
            query = geometry[tested], action_indices[tested], archive.terminal, archive.gain
            pooled, pooled_support = factual_forecast(pool, *query)
            phased, phase_support = factual_forecast(layered, *query)
            supported = pooled_support & phase_support
            target = observed[tested][supported]
            pooled_losses.extend(np.square(pooled[supported] - target).mean(axis=1))
            phase_losses.extend(np.square(phased[supported] - target).mean(axis=1))
        rows.append((len(pooled_losses), mean(pooled_losses) if pooled_losses else None,
                     mean(phase_losses) if phase_losses else None))
    return rows


class LayeredPolicy(Controller):
    def __init__(self, archive, readout, phases, actions, fallback):
        super().__init__(Representation(), fallback)
        self.actions, self.readout = actions, readout
        geometry = readout.encode(archive.before)
        self.layers = {}
        self.targets = archive.gain.copy()
        for stage in np.unique(phases):
            same = phases == stage
            following = self.layers.get(stage - 1)
            live = same & ~archive.terminal
            if following is not None and live.any():
                queries = following.queries(readout.encode(archive.after[live]))
                self.targets[live] += predict([queries], self.targets).max(axis=0)
            self.layers[stage] = Neighbourhood(geometry, archive.commands, archive.trials, same, actions, 1)

    def choose(self, observation, remaining):
        if not isinstance(observation, PublicVector) or remaining <= 1 or remaining not in self.layers:
            return self.fallback, 0.
        queries = self.layers[remaining].queries(self.readout.encode(raw(observation)[None, :]))
        estimates = predict([queries], self.targets).ravel()
        selected = int(estimates.argmax())
        return (self.actions[selected], float(estimates[selected])) if estimates[selected] > 0 else (self.fallback, 0.)

    def action(self, context, remaining, abort=False):
        return self.fallback if abort else self.choose(context[0], remaining)[0]


def policies(interface, trials, actions):
    archive = observations(trials, actions, interface.fixed_retreat)
    fallback = Controller(Representation(), interface.fallback)
    if archive is None or not np.any(archive.gain > 0) or not np.any(np.ptp(archive.before, axis=0) > 1e-9):
        return dict.fromkeys(ARMS, fallback), (), False
    phases = time_labels(trials, actions)
    if len(phases) != len(archive.gain):
        raise ValueError("the phase index disagrees with the common transition archive")
    actions = tuple(sorted(actions))
    readout = Readout(archive.before)
    geometry = readout.encode(archive.before)
    reports = checks(archive, geometry, phases, actions)
    phase_selected = all(count >= MINIMUM_CHECK_ROWS and phased < pooled for count, pooled, phased in reports)
    shared = [Neighbourhood(geometry, archive.commands, archive.trials, phases > 0, actions, 1)]
    depth = min(MAX_DEPTH, interface.horizon - 1)
    observed = SupportedValue(shared, readout, actions, interface.fallback, [archive.observed], True)
    pooled = SupportedValue(shared, readout, actions, interface.fallback, backups(archive, shared, readout, depth), False)
    same_phase = LayeredPolicy(archive, readout, phases, actions, interface.fallback)
    candidates = dict(observed_return=observed, pooled=pooled, same_phase=same_phase,
                      forecast_selected=same_phase if phase_selected else pooled)
    return candidates, reports, phase_selected


def case(family, regime, draw):
    seed = f"phase-value:{family}:{draw}"
    fit, actions, paid_loss = training(family, regime, seed)
    interface = fit.state.interface
    floor, horizon = interface.fixed_retreat, interface.horizon
    choices, reports, chose_phase = policies(interface, fit.trials, actions)
    proof_rows = sum(count for count, _, _ in reports)
    pooled_error = mean(pooled for count, pooled, _ in reports if count) if proof_rows else None
    phase_error = mean(phased for count, _, phased in reports if count) if proof_rows else None
    identity = probe_digest(fit.trials)
    for arm, controller in choices.items():
        value, commands, approved, replays = assess(make, family, regime, seed, DeadlineController(controller))
        forecasts = [controller.choose(trial.observation, horizon)[1] for trial in replays] if isinstance(
            controller, (SupportedValue, LayeredPolicy)) else []
        yield dict(family=family, regime=regime, draw=draw, arm=arm, source=identity, compared_transitions=proof_rows,
                   pooled_factual_error=pooled_error, phase_factual_error=phase_error, selected_phase=chose_phase,
                   approved=approved, actual=value, released=value if approved else floor,
                   forecast=floor + (1 - floor) * mean(forecasts) if forecasts else None, commands=commands,
                   exploration_paid_loss=paid_loss)


def study(family, shard, output, smoke):
    DESIGNS[family].lock()
    draws = (ENGINEERING,) if smoke else DRAWS[shard::SHARDS]
    laws = ("stationary",) if smoke else REGIMES
    rows = [result for law, draw in product(laws, draws) for result in case(family, law, draw)]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=DESIGNS, required=True)
    parser.add_argument("--shard", type=int, choices=range(SHARDS), default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    study(**vars(parser.parse_args()))
