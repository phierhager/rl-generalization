"""Check public-state discovery on the previously reserved protected training logs."""

import argparse
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import write_json
from wide_transfer import checked_cyclic_readout as checked
from wide_transfer import live_replicated_scope_transfer_external as external
from wide_transfer import local_scope_observation_support as support
from wide_transfer import local_scope_supplied_state as disclosed
from wide_transfer.scope_monitor_tasks import KEEP


PREFIXES = 8, 16, 24, 32, 48, 64, 96


def training(family, law):
    panel = external if family in external.NOMINATIONS else support.design
    stream = f'{disclosed.BASE}:{family}:{law}:{disclosed.RESERVED}'

    def scout(_, commands, fallback):
        return support.exploration.Repeated(commands, fallback, f'{stream}:fit-actions')

    with patch.object(support.prior, 'panel', panel):
        (episodes, commands, _), charged = support.prior.collect(family, law, f'{stream}:fit', disclosed.FIT, scout)
    return episodes, commands, charged


def compare_phase_directions(episodes, commands, fitted):
    task = external.tasks.PhaseUnwrapping
    mapping, reverse = {}, {}
    directions = 0
    for episode in episodes:
        observations, pressed, _ = episode
        memory, previous = None, KEEP
        trajectory = checked.path(episode, fitted.readout, fitted.changes)
        for raw, actual, inferred in zip(observations[:-1], pressed, list(trajectory)[:-1], strict=True):
            reading = task.decode_observation(raw)
            memory = task.remember(reading, memory, previous, 'observation')
            phase, tick = memory
            target = reading // (task.size + 1) // 5
            inferred_target, cue, pulse, forecast = inferred
            latent = pulse if pulse is not None else forecast
            for command in commands:
                known = (task.advance(phase, tick, command, 'observation') - target) % task.size
                discovered = (latent + fitted.changes[cue, command] - inferred_target) % fitted.readout.size
                if mapping.setdefault(discovered, known) != known or reverse.setdefault(known, discovered) != discovered:
                    raise ValueError('the inferred action directions must agree up to one state relabeling')
                directions += 1
            previous = actual
    return directions


def assess(family, law):
    episodes, commands, charged = training(family, law)
    budgets = {count: checked.identify(episodes[:count], commands) is not None for count in PREFIXES}
    fitted = checked.identify(episodes, commands)
    record = dict(family=family, law=law, reserve=disclosed.RESERVED, fits=len(episodes), charged=charged,
                  identified=fitted is not None, prefixes=budgets)
    if fitted is not None:
        split = len(episodes) // 2
        placebo = episodes[:split] + [(words, actions[1:] + actions[:1], payout)
                                     for words, actions, payout in episodes[split:]]
        record.update(reveals=fitted.checks[2], predicted=fitted.checks[1], matches=fitted.checks[0],
                      action_blind_matches=fitted.action_blind_checks[0], equivalent_models=fitted.equivalent_models,
                      inferred_states=fitted.readout.size, inferred_groups=fitted.readout.groups,
                      rejected_misaligned_actions=checked.identify(placebo, commands) is None)
        if (family, law) == disclosed.PHASE:
            record['equivalent_decision_directions'] = compare_phase_directions(episodes, commands, fitted)
    return record


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    with disclosed.registration():
        registration = support.seal()
    rows = [assess(*case) for case in disclosed.CASES]
    write_json(args.output, dict(known_source=registration, cases=rows))
