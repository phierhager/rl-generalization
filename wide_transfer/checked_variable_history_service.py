"""Reuse checked continuations at variable public events and asynchronous commitments."""

from collections import Counter, defaultdict
from functools import partial
from statistics import mean
from unittest.mock import patch

from wide_transfer import asynchronous_signal_live_development as signals
from wide_transfer import checked_preview_replay_service as fixed
from wide_transfer import event_preview_replay_development as continuation


event, signal = continuation.event, signals.signal
boundary, trajectory = fixed.boundary, continuation.trial
FIT, COLLECT, RESTORE = fixed.fit, fixed.collect, fixed.restore
DECLARED_ROUTES = continuation.TAG, signal.TAG


def variable_events(words):
    times = defaultdict(list)
    for path in words:
        for key, age in event.events(path):
            if age >= event.PLATEAU:
                times[key].append(age)
    return {key for key, ages in times.items() if len(ages) >= len(words) - 2 and max(ages) - min(ages) >= 2}


def variable_continuation(trials, reference, cap, seed, baseline, variable):
    scout, gather = [], trials.gather

    def capture(actor, count, stage):
        histories = gather(actor, count, stage)
        if stage == 'preview_unstructured':
            scout.extend(histories)
        return histories

    with patch.object(trials, 'gather', capture):
        trigger = event.event_search(trials, reference, cap, seed, balanced=True)
    if trigger not in variable or not trials.clean:
        return ()
    waiting = Counter()
    for words in baseline[0]:
        start = continuation.first(trigger, words)
        if start is not None:
            waiting.update(map(int, words[1:start]))
    omit = waiting.most_common(1)[0][0] if waiting else None
    commands = tuple(command for command in cap.allowed_commands if command != reference.fallback)
    actor = trajectory.DeadlineController(continuation.EventPreview(reference, trigger, omit, commands=commands,
                                                                    seed=f'{seed}:event-continuations'))
    added = trials.gather(actor, trials.available(), 'checked_event_continuations')
    bank = continuation.fit_bank([*added, *scout], trigger, omit, trials.floor)
    return (((continuation.TAG, True, (trigger, omit, tuple(sorted(bank.items())))), ()),) if trials.clean and bank else ()


def collect(trials, reference, cap, seed, archive, *, use_signal):
    if archive:
        tag = archive[0][0][0][0]
        if tag == signal.TAG:
            rules, stage, _ = signals.train(trials, reference, cap, seed, archive, accelerated=True)
            return rules, stage
        old = restore(reference, trials.span - 1, archive[0], evidence=True)
        logs = trials.gather(old, fixed.RECHECK_RESETS, 'preview_archive_recheck')
        if len(logs) == fixed.RECHECK_RESETS and mean(value for _, value in logs) - trials.floor >= .8 * archive[1]:
            return archive[0], 'retained_preview_policy' if tag == fixed.TAG else 'retained_event_policy'
        if not trials.clean:
            return (), 'unverified_preview_archive'

    gather = trajectory.gather
    baseline = gather(trials, reference, boundary.PASSIVE, 'preview_reference')
    if not trials.clean:
        return (), 'unverified_public_history'

    def cached(source, actor, count, stage):
        if source is trials and count == boundary.PASSIVE and stage in ('preview_reference', 'asynchronous_reference'):
            return baseline
        return gather(source, actor, count, stage)

    with patch.object(trajectory, 'gather', cached):
        if (use_signal and baseline is not None and signal.landmarks(baseline[0])
                and trials.available() >= 3 * signal.SURVEY + signal.FIT):
            rules, stage, _ = signals.train(trials, reference, cap, seed, None, accelerated=False)
            if rules or not trials.clean:
                return rules, stage
        variable = variable_events(baseline[0]) if baseline is not None else set()
        if variable and trials.available() >= boundary.RANDOM + 2 * event.HOLDS + 12:
            rules = variable_continuation(trials, reference, cap, seed, baseline, variable)
            if rules or not trials.clean:
                return rules, 'checked_variable_event' if rules else 'unverified_variable_event'
        return COLLECT(trials, reference, cap, seed, None)


def restore(reference, horizon, rules, *, evidence=False):
    (tag, variant, details), receipt = rules[0]
    if tag == signal.TAG:
        return signals.restore(reference, horizon, rules, evidence=evidence)
    if tag == continuation.TAG:
        trigger, omitted, bank = details
        return continuation.restore(reference, horizon, (((tag, variant, (trigger, omitted, dict(bank))), receipt),),
                                    evidence=evidence)
    return RESTORE(reference, horizon, rules, evidence=evidence)


def restore_local(reference, horizon, rules, *, evidence=False):
    if rules[0][0][0] in (*DECLARED_ROUTES, fixed.TAG):
        return restore(reference, horizon, rules, evidence=evidence)
    return fixed.restore_local(reference, horizon, rules, evidence=evidence)


def admitted(self, candidate, proof, ordinary, floor):
    fixed.admitted(self, candidate, proof, ordinary, floor)
    if candidate[2][0][0][0] in DECLARED_ROUTES:
        values = [raw for mode, raw, _, valid in proof['entry_evidence'] if mode == ordinary and valid]
        self.preview_replay_archive = candidate[2], mean(values) - floor


def contradicted(policy, episode):
    words, commands = trajectory.path(episode)
    start = continuation.first(policy.key, words)
    if start is None:
        return False
    key = continuation.signature(words[:start + 1], policy.waiting)
    for (predicted, action), observed, applied in zip(policy.bank.get(key, ()), words[start:], commands[start:]):
        if predicted != observed:
            return True
        if action != applied:
            break
    return False


class Renewal(signals.Renewal):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.event_misses = 0

    def pair_wrapper(self, pair):
        parent = super().pair_wrapper(pair)

        def wrapped(native, checked, baseline, policy, mode, order, score, floor):
            start, changed = self.world.spent, policy is not self.last
            result = parent(native, checked, baseline, policy, mode, order, score, floor)
            actor = getattr(policy, 'base', None)
            if isinstance(actor, continuation.EventPreview):
                if changed:
                    self.last, self.through, self.event_misses = policy, start, 0
                self.active = checked, policy, score
                episode, _, reference, _, receipts = result
                if (self.motion_watch and episode and reference and mode == self.capability.catalogue.ordinary
                        and all(valid for _, valid in receipts)):
                    self.event_misses = self.event_misses + 1 if contradicted(actor, episode) else 0
            return result

        return wrapped

    def watch_type(self, watch):
        inherited, monitor = super().watch_type(watch), self

        class Watch(inherited):
            def alarm(self, candidate, baseline):
                cause = super().alarm(candidate, baseline)
                if cause is None and monitor.event_misses >= 2:
                    monitor.event_misses = 0
                    return 'public_continuation_changed'
                return cause

        return Watch

    def probe(self, number, seed):
        if self.probe_pairs and self.active and isinstance(getattr(self.active[1], 'base', None), continuation.EventPreview):
            return self.test_circuit(number, seed)
        return super().probe(number, seed)


def evaluate(design, identity, namespace, *, use_signal):
    """Keep the frozen pressure and entry test on both new proposal routes."""
    portfolio = signals.portfolio
    inherited = portfolio.summarize

    def summarize(panel, family, law, seed, history, switch, clocks, width):
        outcome = inherited(panel, family, law, seed, history, switch, clocks, width)
        for trial, attempt in zip(outcome['trials'], history['attempts'], strict=True):
            fit = attempt['fitted']
            trial['public_history_status'] = fit.get('preview_replay')
            if attempt['approved']:
                realized = attempt['rules'][0][0][0]
                if realized in DECLARED_ROUTES:
                    trial['route'] = realized
                trial['reused'] |= trial['public_history_status'] in ('retained_preview_policy', 'retained_event_policy',
                                                                      'policy_rechecked', 'decision_rebound')
        return outcome

    def fit(*args):
        with patch.multiple(fixed, collect=partial(collect, use_signal=use_signal), restore=restore):
            return FIT(*args)

    with (patch.multiple(portfolio.replies, restore=restore, restore_local=restore_local, admitted=admitted, Renewal=Renewal),
          patch.multiple(portfolio, fit_joint_reply=fit, summarize=summarize)):
        return portfolio.case(design, identity, delayed_motion=True, joint_replies=True, namespace=namespace)
