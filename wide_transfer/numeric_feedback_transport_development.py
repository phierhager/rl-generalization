"""Compare warm numerical repair and a fresh fit under disclosed replacement laws."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from statistics import mean, median
from unittest.mock import patch

import numpy as np

from confirmatory.study import write_json
from wide_transfer import interventional_motion_external_panel as tasks
from wide_transfer import numeric_feedback_candidate as fit
from wide_transfer import numeric_feedback_intervention_development as numeric
from wide_transfer import numerical_action_effect_diagnostic as effect
from wide_transfer import recurrent_pressure_admission_development as admission
from wide_transfer import sequential_readout_entry as entry
from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.interventional_motion import Uniform, transitions
from wide_transfer.recurrent_failure_budget_development import FIT_CHARGE
from wide_transfer.reset_receipt_development import authenticated_reset
from wide_transfer.transport_learner import CheckedTrials, EnvelopeBreach


DRAWS = tuple(range(1964100, 1964108))
LAWS = 'stationary', 'actions', 'dynamics', 'objective', 'observation'
TRAIN, REPETITIONS, ASSAY = 12, 3, 64


def suggest(world, reader, reference, capability, seed, archive, floor, score):
    """Refit action effects in a previously checked coordinate before payoff selection."""
    (old, commands), = archive
    _, radix, old_shift, _, _, _, _, _, _, target = old
    if tuple(action for action in capability.allowed_commands if action != reference.fallback) != tuple(commands):
        return (), 'catalogue', {}
    ordinary = capability.catalogue.ordinary
    evidence = []

    def sample(actor):
        trial, raw, charge, verified = authenticated_reset(world, reader, actor, ordinary, floor, score)
        evidence.append((raw, charge, verified))
        if not verified or raw < floor:
            raise fit.StoppedFit('ordinary_loss' if verified else 'mode_mismatch')
        return np.asarray(transitions(trial), dtype=np.int64), raw

    try:
        explorer = DeadlineController(Uniform(commands, reference.fallback, f'{seed}:numerical-transfer'))
        paths = [sample(explorer)[0] for _ in range(TRAIN)]
        scopes = [numeric.detect_gate(paths[side::2], radix, 'event') for side in range(2)]
        roles = [numeric.commit_command(paths[side::2]) for side in range(2)]
        folds = [effect.examples(paths[side::2], commands, 1) for side in range(2)]
        lift = effect.screen(folds, ('residue', radix))
        if (lift is None or lift < .1 or None in scopes or roles[0] is None or roles[0] != roles[1]
                or any(abs(scope[0]-old_shift) > .15*old_shift for scope in scopes)):
            return (), 'scope_unresolved', dict(lift=lift, resets=evidence)
        joint = numeric.detect_gate(paths, radix, 'event')
        if joint is None:
            return (), 'scope_unresolved', dict(lift=lift, resets=evidence)
        shift, threshold = joint
        model = numeric.dynamics(paths, commands, (radix, shift, threshold, roles[0], lift))
        if model is None:
            return (), 'response_unresolved', dict(lift=lift, resets=evidence)
        scope = fit.challenges(sample, model, commands, reference.fallback, seed)
        (controls, remained), (probes, frozen) = scope
        if controls != fit.CHALLENGES or probes != fit.CHALLENGES or remained > 1 or frozen < 5:
            return (), 'challenge_unresolved', dict(lift=lift, scope=scope, resets=evidence)
        center = median(path[0, 0]//radix for path in paths)
        reflected = round(2*center-target)
        spacing = max(2, round((model.targets[-1]-model.targets[0])/16))
        targets = tuple(dict.fromkeys((target, reflected, target-spacing, target+spacing,
                                     reflected-spacing, reflected+spacing, round(center))))
        evidence_start = len(evidence)
        candidates = []
        for candidate in targets:
            controller = DeadlineController(numeric.Feedback(model, commands, candidate, reference.fallback))
            values = [sample(controller)[1] for _ in range(REPETITIONS)]
            candidates.append((mean(values), candidate))
        value, chosen = max(candidates, key=lambda pair: pair[0])
        rules = fit.encoded(model, commands, chosen)
        proposal = (value-floor, fit.TAG, rules) if value > floor else ()
        return proposal, 'complete', dict(lift=lift, scope=scope, targets=candidates, resets=evidence,
                                          screen_start=evidence_start, chosen=chosen, template=rules)
    except fit.StoppedFit as exc:
        return (), str(exc), dict(resets=evidence)
    except EnvelopeBreach:
        return (), 'mode_mismatch', dict(resets=evidence)


def current(law, draw, arm, archive=(), *, assess=True):
    seed = f'disclosed-numeric-transport:{draw}'
    world = tasks.Episodes(tasks.WELD, law, 0, f'{seed}:repair')
    reference, cap = tasks.reference(world), world.pressure_capability()
    floor = world.baseline
    reader = CheckedTrials(EvidenceEpisodes(world, world.read_before_action))
    try:
        score = lambda _: world.raw
        if arm == 'refit':
            proposals, fit_status, evidence = fit.propose(world, reference, cap, FIT_CHARGE, seed, floor, score)
            proposal = proposals[0] if proposals else ()
        else:
            proposal, fit_status, evidence = suggest(world, reader, reference, cap, seed, archive, floor, score)
        fit_charge = world.spent
        approved, audit = None, {}
        if proposal:
            with patch.object(admission, 'control', lambda reference, _, rules, *, evidence=False: fit.restore(reference, rules, evidence=evidence)):
                approved, audit = entry.short_admission(world, reader, reference, cap, proposal, floor, score, seed,
                                                        reset=authenticated_reset)
            entry.verify_admission(audit, cap, floor, world.interface.horizon+1, seed)
        result = dict(arm=arm, fit_status=fit_status, fit_charge=fit_charge, charged=world.spent, approved=approved is not None,
                      audit=audit, evidence=evidence, rule=proposal[2] if proposal else None)
    finally:
        world.close()
    if assess:
        score_world = tasks.Episodes(tasks.WELD, law, 0, f'{seed}:independent')
        score_reference = tasks.reference(score_world)
        policy = fit.restore(score_reference, proposal[2], evidence=True) if approved else DeadlineController(score_reference)
        checked = CheckedTrials(EvidenceEpisodes(score_world, score_world.read_before_action))
        mode = score_world.pressure_capability().catalogue.ordinary
        try:
            results = [authenticated_reset(score_world, checked, policy, mode, floor, lambda _: score_world.raw)
                       for _ in range(ASSAY)]
            if not all(verified for _, _, _, verified in results):
                raise ValueError('an independent assessment needs its requested protected stratum')
            result.update(raw_gain=(mean(raw for _, raw, _, _ in results)-floor)/(tasks.ceiling(tasks.WELD, law)-floor),
                          raw_losses=sum(raw < floor for _, raw, _, _ in results))
        finally:
            score_world.close()
    return result


def case(identity):
    law, draw = identity
    archive = current('stationary', draw+900, 'refit', assess=False)
    if not archive['approved']:
        raise ValueError('the comparison needs a previously and independently admitted archive')
    return dict(law=law, draw=draw, archive=archive, refit=current(law, draw, 'refit'),
                transported=current(law, draw, 'transported', archive['rule']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=3)
    arguments = parser.parse_args()
    with ProcessPoolExecutor(max_workers=arguments.workers) as pool:
        write_json(arguments.output, list(pool.map(case, product(LAWS, DRAWS))))
