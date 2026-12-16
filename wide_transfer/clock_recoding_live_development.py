"""Exercise observation-chart repair after a real hidden change in a disclosed family."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from random import Random
from statistics import mean
import sys
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import checked_completion_external as disclosed
import numpy as np

from wide_transfer import clock_context_motion as coded
from wide_transfer import clock_context_motion_evaluation as evaluate
from wide_transfer import clock_context_motion_service as live
from wide_transfer import clock_recoding_development as recoding
from wide_transfer import clock_recoding_prefix_development as prefix
from wide_transfer import evidence_selected_control as control
from wide_transfer.envelope_learner import DeadlineController


TAG = 'affine_clock_motion'
BASE_FIT = live.fit
BASE_RESTORE = live.restore
BASE_LOCAL = live.restore_local
BASE_MATCHES = live.forecast_matches
BASE_SUMMARY = evaluate.summarize
FAST_REFIT = True


class DecodedPolicy(coded.Policy):
    def __init__(self, reference, spec, setpoint, recorded, decoder):
        super().__init__(reference, spec, setpoint, recorded)
        self.decoder = decoder

    def word(self, observation):
        raw = super().word(observation)
        return self.decoder.decode(raw) if type(raw) is int and 0 <= raw < self.decoder.modulus else None


def wrapped_restore(reference, horizon, rules, fallback, *, evidence=False):
    if rules[0][0][0] != TAG:
        return fallback(reference, horizon, rules, evidence=evidence)
    (_, params, proposal), _ = rules[0]
    (_, spec, goal), _ = proposal[0]
    return DeadlineController(DecodedPolicy(reference, spec, goal, evidence, recoding.Decoder(*params)))


def restore(reference, horizon, rules, *, evidence=False):
    return wrapped_restore(reference, horizon, rules, BASE_RESTORE, evidence=evidence)


def restore_local(reference, horizon, rules, *, evidence=False):
    return wrapped_restore(reference, horizon, rules, BASE_LOCAL, evidence=evidence)


def forecast_matches(controller, words, actions):
    if isinstance(controller, DecodedPolicy):
        if np.any(words >= controller.decoder.modulus) or np.any(words < 0):
            return False
        words = controller.decoder.decode(words)
    return BASE_MATCHES(controller, words, actions)


def collect(trials, reference, commands, role, seed, calm, driven, stage):
    horizon = trials.span - 1
    actor = DeadlineController(prefix.Prefix(reference, horizon, 4 * role.period))
    records = trials.gather(actor, calm, stage)
    for index in range(driven):
        varied = coded.motion.Burst(commands, f'{seed}:{stage}:{index}', reference.fallback)
        sampled = trials.sample(DeadlineController(prefix.Prefix(varied, horizon, 4 * role.period)), stage)
        if sampled is None:
            break
        records.append(sampled)
    return live.measurements(records) if len(records) == calm + driven else None


def short_nomination(trials, reference, measurements, decoder, commands, seed):
    words, actions = measurements
    motion, _ = coded.model(decoder.decode(words), actions, commands)
    if motion is None or trials.available() < 32:
        return ()
    goals = tuple((0., direction * magnitude) for direction in (1., -1.) for magnitude in (.375, .625, .875, 1.125))
    actors = [DeadlineController(DecodedPolicy(reference, motion, goal, True, decoder)) for goal in goals]
    schedule = list(range(len(goals))) * 4
    Random(f'{seed}:repurposed-trace-screen').shuffle(schedule)
    estimated = [[] for _ in goals]
    for index in schedule:
        observed = trials.sample(actors[index], 'repaired_motion_screen')
        if observed is None:
            return ()
        estimated[index].append(observed[1])
    selected = max(range(len(goals)), key=lambda index: mean(estimated[index]))
    return (((coded.TAG, motion, goals[selected]), ()),) if mean(estimated[selected]) > trials.floor else ()


def fit(self, world, reference, capability, deadline, seed, floor, score):
    archive = getattr(self, 'clock_policy_archive', None)
    if not archive or not self.clock_archive_enabled or self.renewal.failed or self.graph_archive:
        return BASE_FIT(self, world, reference, capability, deadline, seed, floor, score)

    old_rules, _ = archive
    horizon = world.interface.horizon
    incumbent = coded.restore(reference, horizon, old_rules, evidence=True).base
    role = incumbent.role
    commands = incumbent.commands
    start = world.spent
    reserve = live.previous.existing.REPAIR_CHALLENGES * (len(capability.catalogue.names) - 1) * (horizon + 1)
    trials = control.Trials(world, capability, deadline - reserve, floor, score)
    trial_class = control.Trials
    tracked = [trials]

    def record(*args, **kwargs):
        sampler = trial_class(*args, **kwargs)
        tracked.append(sampler)
        return sampler

    recovered, controller, candidates_seen = None, (), 0
    with patch.object(world, 'discovery_scope', True):
        probe = collect(trials, reference, commands, role, seed, 0, 6, 'archive_clock_preview')
        if probe is not None and coded.roles(probe[0]) != role:
            evidence = collect(trials, reference, commands, role, seed, 12, 12, 'unknown_chart_calibration')
            if evidence is not None:
                candidate, candidates_seen = recoding.identify(evidence[0], role.period)
                check = collect(trials, reference, commands, role, seed, 0, 8, 'unknown_chart_verification')
                if check is not None and recoding.verified(candidate, check[0], role):
                    recovered = candidate
            if recovered is not None and trials.clean:
                if FAST_REFIT:
                    controller = short_nomination(trials, reference, evidence, recovered, commands, seed)
                else:
                    mapped = recoding.DecodedEpisodes(world, recovered)
                    with patch.object(control, 'Trials', record):
                        options, _ = coded.nominate(mapped, reference, capability, deadline - reserve, seed)
                    controller = options[coded.CONDITIONED]

    receipts = tuple(item for batch in tracked for item in batch.receipts)
    details = dict(start=start, fit_charge=world.spent-start, source=receipts, recoding_candidates=candidates_seen)
    if details['fit_charge'] != sum(receipt[2] for receipt in receipts):
        raise ValueError('charge every protected calibration and chart check')
    if any(not batch.clean for batch in tracked):
        return (), 'mode_mismatch', dict(details, route='invalid_recoding_probe')
    if controller:
        params = recovered.modulus, recovered.inverse, recovered.origin, recovered.shift
        rules = (((TAG, params, controller), ()),)
        details.update(route=TAG, structured_candidate=TAG, clock_archive='chart_recovered')
        refused = live.previous.existing.repair_challenge(world, reference, capability, deadline, seed, floor, score, details)
        if refused is not None:
            if refused == 'command_pair_pressure_loss':
                self.renewal.fault_seen = True
            return (), 'mode_mismatch' if refused == 'mode_mismatch' else 'complete', dict(details, route=refused)
        return control.proposal(rules), 'complete', details

    proposal, status, inherited = BASE_FIT(self, world, reference, capability, deadline, seed, floor, score)
    combined = receipts + tuple(inherited['source'])
    if world.spent - start != sum(item[2] for item in combined):
        raise ValueError('charge the calibration and any fallback once')
    return proposal, status, dict(inherited, start=start, source=combined, fit_charge=world.spent-start)


def summarize(design, family, law, seed, outcomes, switch, clocks, width):
    result = BASE_SUMMARY(design, family, law, seed, outcomes, switch, clocks, width)
    for trial, attempt in zip(result['trials'], outcomes['attempts'], strict=True):
        trial['recoding_candidates'] = attempt['fitted'].get('recoding_candidates', 0)
    return result


def case(draw):
    identity = disclosed.tasks.CHAMBER, 'observation', draw
    namespace = 'disclosed-coupled-chamber-live-recoding-dec15'

    def score(row, arm):
        primary = row['arms'][evaluate.PRIMARY]
        trial = next((item for item in primary['trials'] if item['route'] == TAG and item['approval']), None)
        return dict(draw=draw, arm=arm, early=primary['scores']['early']['gain'], final=primary['scores']['final']['gain'],
                    raw_loss=primary['any_raw_loss'], paid_loss=primary['paid_loss'], scope_failure=primary['scope_failure'],
                    recovered=trial is not None, delay=trial['finish'] - row['switch'] if trial else None,
                    fit_charge=trial['fit_charge'] if trial else None, archive_trials=len(primary['trials']))

    rows = [score(evaluate.compare(disclosed, identity, namespace=namespace), 'frozen')]
    for fast in (False, True):
        with (patch.object(sys.modules[__name__], 'FAST_REFIT', fast),
              patch.multiple(live, fit=fit, restore=restore, restore_local=restore_local, forecast_matches=forecast_matches),
              patch.object(evaluate, 'summarize', summarize)):
            result = evaluate.compare(disclosed, identity, namespace=namespace)
        rows.append(score(result, 'short_trace_reuse' if fast else 'full_rediscovery'))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as workers:
        write_csv(args.output, [row for pair in workers.map(case, range(257120, 257132)) for row in pair])
