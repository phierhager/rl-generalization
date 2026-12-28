"""Measure how scope keys affect already disclosed composed engineering policies."""

import argparse
from collections import Counter
from math import fsum
from pathlib import Path

from confirmatory.study import write_csv
from wide_transfer import feedback_composition_panel as design
from wide_transfer.core import episode
from wide_transfer.decision_guard import DecisionGuard, EvidenceEpisodes
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.feedback_composition import ARMS, compile_program, followup_program
from wide_transfer.feedback_composition_guard import guarded_policy
from wide_transfer.guarded_transfer import SCOPE_EPISODES, SCOPE_REPEATS
from wide_transfer.monitored_stage_counts import verified_shard
from wide_transfer.scope_path_coverage import retention
from wide_transfer.transport_learner import CheckedTrials


RESETS = 384


def replay(family, law, seed, program, retained=None):
    native = design.Episodes(family, law, 0, seed)
    try:
        reference = DeadlineController(design.reference(native))
        horizon = native.interface.horizon
        proposed = compile_program(reference, program, horizon)
        if retained is None:
            policy = DeadlineController(DecisionGuard(proposed, proposed, horizon, {}, True))
        else:
            scope = tuple((remaining, action, (reading,)) for remaining, action, reading in retained)
            policy = guarded_policy(reference, (program, scope), horizon)
        trial = episode(CheckedTrials(EvidenceEpisodes(native, native.read_before_action)), horizon + 1, policy)
        observation, reading = trial.observation
        base = reference.representation.start(observation)
        candidate = proposed.representation.start(observation)
        exact, shared = [], []
        for remaining, action, outcome in trial.trace:
            if action != reference.action(base, remaining):
                key = remaining, action, reading
                followup = proposed.base.replacement(candidate, remaining)
                exact.append(key)
                shared.append(('cue', candidate.observation, action, reading) if followup == action else key)
            observation, reading = outcome.observation
            base = reference.representation.advance(base, action, observation)
            candidate = proposed.representation.advance(candidate, action, observation)
        if native.blocked or retained is not None and tuple(exact) != retained:
            raise ValueError('the protected replay failed to retain its designated prefix of changes')
        return (tuple(exact), tuple(shared)), native.raw
    finally:
        native.close()


def assess(family, law, program):
    fitting = Counter(), Counter()
    fresh = Counter(), Counter()
    floor = design.FAMILIES[family].baseline
    for index in range(RESETS):
        seed = f'feedback-scope-replay:{family}:{law}:fit:{index}'
        paths, payout = replay(family, law, seed, program)
        for bank, path in zip(fitting, paths, strict=True):
            bank[path, payout < floor] += 1
        seed = f'feedback-scope-replay:{family}:{law}:deploy:{index}'
        paths, payout = replay(family, law, seed, program)
        exact, roles = paths
        returns = tuple(replay(family, law, seed, program, exact[:length])[1] for length in range(len(exact))) + (payout,)
        followups = tuple(sum(len(key) == 4 for key in roles[:length]) for length in range(len(exact) + 1))
        for bank, path in zip(fresh, paths, strict=True):
            bank[path, returns, followups] += 1
    for group, observed, probes in zip(('time', 'cue'), fitting, fresh, strict=True):
        fit = ((path, loss, count / RESETS) for (path, loss), count in observed.items())
        weights = retention(fit, (path for path, _, _ in probes), SCOPE_EPISODES, SCOPE_REPEATS)
        full = exposed = double = guarded = unscoped = harm = exposed_harm = 0.
        for ((path, returns, followups), count), probabilities in zip(probes.items(), weights, strict=True):
            mass = count / RESETS
            full += mass * probabilities[-1] if path else 0.
            exposed += mass * (1. - probabilities[0])
            double += mass * fsum(p for p, commands in zip(probabilities, followups, strict=True) if commands == 2)
            guarded += mass * fsum(value * p for p, value in zip(probabilities, returns, strict=True))
            unscoped += mass * returns[-1]
            joint = mass * fsum(p for p, value in zip(probabilities[1:], returns[1:], strict=True) if value < floor)
            harm += joint + mass * probabilities[0] * (returns[0] < floor)
            exposed_harm += joint
        yield dict(family=family, regime=law, keys=group, engineering_draw=design.ENGINEERING, resets=RESETS,
                   guarded_gain=guarded - floor, unscoped_gain=unscoped - floor, all_changes=full, changed=exposed,
                   both_followups=double, raw_harm=harm, conditional_harm=exposed_harm / exposed if exposed else None)


def run(source, output):
    seal, rows = design.lock(), []
    for family in design.FAMILIES:
        _, cases = verified_shard(source / f'{family}-0.jsonl.gz', seal)
        expected = set(design.regimes(family))
        for case in cases:
            if case['family'] != family or case['draw'] != design.ENGINEERING or case['regime'] not in expected:
                raise ValueError('the replay requires the original engineering roster')
            law = case['regime']
            expected.remove(law)
            repair = case['arms'][ARMS[-1]].get('repair') or {}
            program = repair.get('candidate')
            if followup_program(program) and len(program[1][-1]) == 2:
                rows.extend(assess(family, law, program))
        if expected:
            raise ValueError('the engineering archive omitted a law')
    output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(output, rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    options = parser.parse_args()
    run(options.source, options.output)
