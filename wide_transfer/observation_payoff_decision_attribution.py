"""Measure archive decision errors in the verified complete-decoder comparison."""

import argparse
from csv import DictReader
from pathlib import Path

import numpy as np

from confirmatory.study import file_hash, read_json, write_csv
from wide_transfer import observation_payoff_binding_development as study


SOURCE = 'observation-payoff-binding-development'


def decision_margins(public, weights, mappings, indices, truth_index, histories):
    """Compare archive command margins over every complete plausible readout assignment."""
    model = study.model
    width = public.unknown + 1
    history_weights = weights[1 + width:].reshape(len(model.DECAY), width, weights.shape[1])
    changes = np.zeros(len(indices), dtype=int)
    losses = np.zeros((len(mappings), len(indices)))
    scale = np.zeros(len(mappings))
    visited = 0
    known = {word: np.array([public.word(mapping.get(word)) for mapping in mappings])
             for words, actions, _ in histories for word in words[:len(actions)]}
    for words, actions, _ in histories:
        traces = np.zeros((len(mappings), len(model.DECAY), width))
        for word in words[:len(actions)]:
            codes = known[word]
            if not np.any(codes == public.unknown):
                scores = weights[0] + weights[1 + codes] + np.einsum('mrl,rlc->mc', traces, history_weights)
                winners = np.argmax(scores, axis=1)
                visited += 1
                changes += winners[indices] != winners[truth_index]
                maximum = scores.max(axis=1)
                losses += maximum[:, None] - scores[:, winners[indices]]
                scale += maximum - scores.min(axis=1)
            traces = model.DECAY * traces + (1. - model.DECAY) * public.codes[codes, None, :]
    if not visited or np.any(scale <= 0.):
        raise ValueError('the diagnostic needs scored decisions and a nonzero score range for each mapping')
    return visited, changes, losses/scale[:, None]


def replay(family, draw, signed):
    design = study.composition.disclosed
    seed = f'{study.NAMESPACE}:{family}:{draw}'
    binding, model, fitted = study.binding, study.model, study.fitted

    def logs(regime, label, amount):
        def gather(trials, capability):
            fallback = design.reference(trials.world).fallback
            commands = tuple(sorted(set(capability.allowed_commands) - {fallback}))
            exploration = binding.exploration.Repeated(commands, fallback, f'{seed}:{label}:assignments')
            actor = fitted.DeadlineController(exploration)
            return fitted.histories(trials.gather(actor, amount, label)), commands, trials.span - 1

        return study.protected(design, family, regime, f'{seed}:{label}', amount, gather)

    (archive, commands, horizon), source_charge = logs('stationary', 'archive', binding.ARCHIVE)
    (recent, current_commands, target_horizon), fit_charge = logs('observation', 'fit', binding.CURRENT)
    if (commands, horizon) != (current_commands, target_horizon):
        raise ValueError('only the frozen command and horizon interface supports this joint replay')
    old_fit = model.fit_returns(archive, commands, model.HISTORY, horizon)
    public, weights = old_fit
    current, _ = model.fit_returns(recent, commands, model.HISTORY, horizon)
    source, target = (binding.profiles(dataset, commands, horizon, features.labels)
                      for dataset, features in ((archive, public), (recent, current)))
    candidates = study.profile_assignments(source, target)
    (payoff_error, _, best), profile_error = study.rank(candidates, old_fit, current, recent, commands, horizon)
    truth = study.composition.true_binding(design.TASKS[family], 'observation', public.labels)
    if truth is None or not any(candidate == truth for _, candidate in candidates):
        raise ValueError('the signed pure-edit diagnostic requires the correct full decoder in the bank')
    mappings = [candidate for _, candidate in candidates]
    indices = [0, mappings.index(best)]
    truth_index = mappings.index(truth)
    visited, changes, margins = decision_margins(public, weights, mappings, indices, truth_index, recent)
    records = []
    for index, name in enumerate((study.GEOMETRY, study.PAYOFF)):
        observed = signed[family, draw, name]
        mapping = mappings[indices[index]]
        correct = sum(mapping.get(word) == prior for word, prior in truth.items())
        if ((len(candidates), correct, source_charge, fit_charge) != tuple(int(observed[key]) for key in
               ('nominations', 'correct_readouts', 'source_charge', 'fit_charge'))
                or float(observed['rank_error']) != payoff_error or float(observed['profile_rank_error']) != profile_error):
            raise ValueError('reconstruct the exact signed pilot selection before attributing its decisions')
        records.append(dict(family=family, draw=draw, arm=name, readouts=len(truth), correct_readouts=correct,
                            decision_opportunities=visited, action_disagreements=changes[index],
                            disagreement_rate=changes[index]/visited, margin_loss=margins[truth_index, index],
                            compatible_mean_margin=margins[:, index].mean(), compatible_max_margin=margins[:, index].max(),
                            assessment_gain=float(observed['gain'])))
    return records


def report(directory):
    arms = directory / f'{SOURCE}-arms.csv'
    receipt = read_json(directory / f'{SOURCE}-verification.json')
    if receipt['sha256']['arms.csv'] != file_hash(arms):
        raise ValueError('require the signed and independently replayed study output')
    families = study.composition.disclosed.PURE_READOUT
    with arms.open(newline='', encoding='utf-8') as stream:
        signed = {(row['family'], int(row['draw']), row['arm']): row for row in DictReader(stream)
                  if row['family'] in families and row['law'] == 'observation' and row['arm'] in (study.GEOMETRY, study.PAYOFF)}
    if len(signed) != 64:
        raise ValueError('require all 32 matched auction and hydraulic histories')
    return [row for family in families for draw in range(2290700, 2290716) for row in replay(family, draw, signed)]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    rows = report(args.source)
    write_csv(args.output, rows)
