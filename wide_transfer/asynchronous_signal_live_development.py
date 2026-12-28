"""Withdraw and recertify a checked asynchronous signal policy after a live edit."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import permutations, product
from pathlib import Path
from statistics import mean
from unittest.mock import patch

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import asynchronous_signal_development as signal
from wide_transfer import checked_preview_replay_service as prior
from wide_transfer import delayed_joint_reply_portfolio as portfolio


service, motion = portfolio.replies, prior.motion
ORIGINAL = motion.fit
LATEST, ARCHIVED, REBOUND = 'cold_signal', 'rechecked_signal', 'rebound_signal'
NAMESPACE = 'disclosed-live-asynchronous-signal'
RECHECK, COMMITMENT_CHECK = 8, 6
SHORT_QUERIES, SHORT_CONFIDENCE = 18, .95


def check_channel(trials, reference, idle, request, drive):
    actor = signal.SignalController(reference, request, idle, drive)
    waves = signal.evidence.gather(trials, actor, RECHECK, 'signal_recheck_channel')
    if waves is None:
        return ()
    labels, strength = signal.catalogue(waves[0][::2], idle, request)
    second, confidence = signal.catalogue(waves[0][1::2], idle, request)
    return labels if labels and labels == second and min(strength, confidence) >= signal.STABILITY else ()


def recheck(trials, reference, archive, accelerated):
    rules, gain = archive
    (_, _, (old, _, _)), _ = rules[0]
    _, _, drive, _, commands = old
    baseline = signal.evidence.gather(trials, reference, RECHECK, 'signal_recheck_landmarks')
    current = signal.landmarks(baseline[0]) if baseline is not None else None
    if not current:
        return None, ()
    idle, request = current
    alternatives = (drive, *(command for command in commands if command != drive)) if accelerated else (drive,)
    for channel in alternatives:
        labels = check_channel(trials, reference, idle, request, channel)
        if labels:
            break
    else:
        return None, ()
    frame = request, idle, channel, labels, commands
    if frame != old or accelerated:
        return frame, ()
    policy = signal.evidence.DeadlineController(signal.restore(reference, trials.span - 1, rules))
    checked = trials.gather(policy, COMMITMENT_CHECK, 'signal_recheck_objective')
    if len(checked) == COMMITMENT_CHECK and mean(raw for _, raw in checked)-trials.floor >= .8*gain:
        return frame, rules
    return frame, ()


def rebind(trials, reference, frame, archive):
    """Use the old command permutation as a shortlist and validate the selected rule."""
    (_, _, (_, table, _)), _ = archive[0][0]
    request, idle, drive, labels, commands = frame
    if set(table) != set(commands):
        return ()
    candidates = np.asarray(tuple(permutations(table)))
    posterior = np.full(len(candidates), 1. / len(candidates))

    def assign(label):
        probabilities = [posterior[candidates[:, label] == action].sum() for action in commands]
        return commands[min(range(len(commands)), key=lambda index: abs(probabilities[index] - .5))]

    exploring = signal.SignalController(reference, request, idle, drive, labels=labels, decide=assign)
    actor = signal.evidence.DeadlineController(exploring)
    positive = 0
    for _ in range(SHORT_QUERIES):
        observed = trials.sample(actor, 'signal_decision_permutation')
        if observed is None:
            return ()
        if exploring.choice is None:
            continue
        value = observed[1] > trials.floor
        positive += value
        reading, chosen = exploring.choice
        match = candidates[:, reading] == chosen
        posterior *= np.where(match == value, .98, .02)
        posterior /= posterior.sum()
        winner = int(posterior.argmax())
        if positive >= 2 and posterior[winner] >= SHORT_CONFIDENCE:
            proposal = (((signal.TAG, 'permutation', (frame, tuple(map(int, candidates[winner])), True)), ()),)
            candidate = signal.evidence.DeadlineController(signal.restore(reference, trials.span - 1, proposal))
            checks = trials.gather(candidate, COMMITMENT_CHECK, 'signal_permutation_check')
            if len(checks) == COMMITMENT_CHECK and mean(result for _, result in checks) - trials.floor >= .8 * archive[1]:
                return proposal
            return ()
    return ()


def train(trials, reference, cap, seed, archive, accelerated):
    frame, rules = recheck(trials, reference, archive, accelerated) if archive else (None, ())
    if rules:
        return rules, 'policy_rechecked', True
    reused = frame is not None
    if frame is None and trials.clean:
        frame = signal.survey(trials, reference, cap)
    if not trials.clean:
        return (), 'scope_failed', reused
    if accelerated and archive and reused:
        bound = rebind(trials, reference, frame, archive)
        if bound or not trials.clean:
            return bound, 'decision_rebound' if bound else 'scope_failed', True
    rules, details = signal.learn(trials, reference, frame, seed, True)
    return rules, details['goal'], reused


def fit(self, native, reference, cap, end, seed, floor, score, *, reuse, accelerated):
    if self.renewal.failed or self.renewal.fault_seen:
        return ORIGINAL(self, native, reference, cap, end, seed, floor, score)
    archive = getattr(self, 'signal_archive', None) if reuse else None
    start = native.spent
    challenge = motion.previous.existing
    reserve = challenge.REPAIR_CHALLENGES*(len(cap.catalogue.names)-1)*(native.interface.horizon+1)
    trials = signal.Trials(native, cap, end-reserve, floor, score)
    with patch.object(native, 'discovery_scope', True):
        rules, stage, reused = train(trials, reference, cap, seed, archive, accelerated)
    source = tuple(trials.receipts)
    if native.spent-start != sum(item[2] for item in source):
        raise ValueError('signal reacquisition must preserve every protected interaction receipt')
    report = dict(start=start, source=source, fit_charge=native.spent-start, route=signal.TAG,
                  joint_reply=stage, joint_reply_reused=reused)
    if not trials.clean:
        return (), 'mode_mismatch', report
    if rules:
        report['structured_candidate'] = signal.TAG
        decline = challenge.repair_challenge(native, reference, cap, end, seed, floor, score, report)
        if decline:
            if decline == 'command_pair_pressure_loss':
                self.renewal.fault_seen = True
            return (), 'mode_mismatch' if decline == 'mode_mismatch' else 'complete', dict(report, route=decline)
        return prior.delayed.evidence.proposal(rules), 'complete', report
    fallback, outcome, initial = ORIGINAL(self, native, reference, cap, end, seed, floor, score)
    log = source+tuple(initial['source'])
    if native.spent-start != sum(item[2] for item in log):
        raise ValueError('the fallback must retain all signal acquisition charges')
    return fallback, outcome, dict(initial, start=start, source=log, fit_charge=native.spent-start,
                                    joint_reply=stage, joint_reply_reused=reused)


def restore(reference, horizon, rules, *, evidence=False):
    if rules[0][0][0] == signal.TAG:
        return signal.evidence.DeadlineController(signal.restore(reference, horizon, rules, evidence=evidence))
    return prior.restore(reference, horizon, rules, evidence=evidence)


def restore_local(reference, horizon, rules, *, evidence=False):
    if rules[0][0][0] == signal.TAG:
        return restore(reference, horizon, rules, evidence=evidence)
    return prior.restore_local(reference, horizon, rules, evidence=evidence)


def admitted(self, candidate, proof, ordinary, floor):
    prior.admitted(self, candidate, proof, ordinary, floor)
    if candidate[2][0][0][0] == signal.TAG:
        self.signal_archive = candidate[2], mean(raw for mode,raw,_,valid in proof['entry_evidence']
                                                 if mode == ordinary and valid)-floor


def matches(policy, episode):
    words, _ = signal.evidence.path(episode)
    if not words or words[0] != policy.idle or policy.request not in words:
        return False
    stopping = words.index(policy.request)
    signals = [word for word in words[:stopping] if word != policy.idle]
    if len(signals) < signal.MIN_READS or any(word not in policy.labels for word in signals):
        return False
    counts = [signals.count(label) for label in policy.labels]
    return max(counts) >= signal.STABILITY*len(signals)


class Renewal(prior.Renewal):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.signal_misses = 0

    def pair_wrapper(self, pair):
        previous = super().pair_wrapper(pair)

        def compare(native, checked, baseline, policy, mode, order, score, floor):
            start, changed = self.world.spent, policy is not self.last
            result = previous(native, checked, baseline, policy, mode, order, score, floor)
            actor = getattr(policy, 'base', None)
            if isinstance(actor, signal.SignalController):
                if changed:
                    self.last, self.through, self.signal_misses = policy, start, 0
                self.active = checked, policy, score
                episode, _, reference, _, receipts = result
                if (self.motion_watch and episode and reference and mode == self.capability.catalogue.ordinary
                        and all(valid for _, valid in receipts)):
                    self.signal_misses = 0 if matches(actor, episode) else self.signal_misses+1
            return result

        return compare

    def watch_type(self, watch):
        inherited, monitor = super().watch_type(watch), self

        class Watch(inherited):
            def alarm(self, candidate, baseline):
                cause = super().alarm(candidate, baseline)
                if cause is None and monitor.signal_misses >= 2:
                    monitor.signal_misses = 0
                    return 'asynchronous_signal_changed'
                return cause

        return Watch

    def probe(self, number, seed):
        if self.probe_pairs and self.active and isinstance(getattr(self.active[1], 'base', None), signal.SignalController):
            return self.test_circuit(number, seed)
        return super().probe(number, seed)


def service_history(identity, arm, namespace):
    def build(*args):
        return fit(*args, reuse=arm != LATEST, accelerated=arm == REBOUND)

    with (patch.multiple(service, restore=restore, restore_local=restore_local, admitted=admitted, Renewal=Renewal),
          patch.object(portfolio, 'fit_joint_reply', build)):
        return portfolio.case(signal.design, identity, delayed_motion=True, joint_replies=True, namespace=namespace)


def compare(identity, *, shortlist=False):
    law, draw = identity
    rows = []
    arms = (LATEST, ARCHIVED, REBOUND) if shortlist else (LATEST, ARCHIVED)
    for arm in arms:
        result = service_history((signal.FAMILY, law, draw), arm, NAMESPACE)
        outcome = result['arms'][portfolio.live.PRIMARY]
        repairs = [item for item in outcome['trials'] if item['approval'] and item['route'] == signal.TAG
                   and item['start'] >= result['switch']]
        first = next(iter(repairs),None)
        alarm = next(((at,cause) for at,cause in outcome['alarms'] if at >= result['switch']),None)
        row = dict(law=law, draw=draw, arm=arm, repair=bool(first), reused=bool(first and first['joint_reply_reused']),
                   repair_delay=first['finish']-result['switch'] if first else None,
                   detection_delay=alarm[0]-result['switch'] if alarm else None,
                   cause=alarm[1] if alarm else None, cumulative=outcome['cumulative_gain'],
                   raw=outcome['any_raw_loss'], paid=outcome['paid_loss'], scope=outcome['scope_failure'],
                   **{phase: score['gain'] for phase, score in outcome['scores'].items()})
        if shortlist:
            row.update(rebound=bool(first and first['joint_reply'] == 'decision_rebound'),
                       repaired_by_early=bool(first and first['finish'] <= result['clocks']['early']))
        rows.append(row)
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--first-draw', type=int, required=True)
    parser.add_argument('--draws', type=int, default=8)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--shortlist', action='store_true')
    args = parser.parse_args()
    cases = product(signal.design.regimes(signal.FAMILY), range(args.first_draw, args.first_draw+args.draws))
    with ProcessPoolExecutor(max_workers=4) as pool:
        run = partial(compare, shortlist=args.shortlist)
        write_csv(args.output, [row for group in pool.map(run, cases) for row in group])
