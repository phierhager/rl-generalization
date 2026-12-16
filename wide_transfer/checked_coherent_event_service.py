"""Offer reusable feedback after a checked variable event under the published live audit."""

from collections import Counter
from functools import partial
from unittest.mock import patch

from wide_transfer import checked_variable_history_service as prior
from wide_transfer import coherent_event_composition_development as development


BASE_RESTORE = prior.restore
acquisition, feedback = development.prior.acquisition, development.prior
TAG = feedback.TAG


def collect(trials, reference, capability, seed, baseline, variable, *, coherent):
    scouts, gather = [], trials.gather

    def capture(actor, count, label):
        histories = gather(actor, count, label)
        if label == 'preview_unstructured':
            scouts.extend(histories)
        return histories

    with patch.object(trials, 'gather', capture):
        trigger, _ = acquisition.search(trials, reference, capability, seed, ranked=True, reference_context=True)
    if trigger not in variable or not trials.clean:
        return ()
    idle, = set(map(int, baseline[1].ravel()))
    commands = tuple(command for command in capability.allowed_commands if command != reference.fallback)
    if coherent:
        policy, traces, _ = development.learn(trials, reference, trigger, scouts, commands, idle, seed)
        if policy or not trials.clean:
            return policy
    else:
        explorer = prior.continuation.EventPreview(reference, trigger, None, commands=commands,
                                                    seed=f'{seed}:event-continuations')
        actor = prior.trajectory.DeadlineController(explorer)
        traces = gather(actor, trials.available(), 'checked_event_continuations')
    waiting = Counter()
    for words in baseline[0]:
        start = prior.continuation.first(trigger, words)
        if start is not None:
            waiting.update(map(int, words[1:start]))
    omit = waiting.most_common(1)[0][0] if waiting else None
    bank = prior.continuation.fit_bank([*traces, *scouts], trigger, omit, trials.floor)
    return (((prior.continuation.TAG, True, (trigger, omit, tuple(sorted(bank.items())))), ()),) if bank and trials.clean else ()


def restore(reference, horizon, rules, *, evidence=False):
    if rules[0][0][0] == TAG:
        return feedback.restore(reference, horizon, rules, evidence=evidence)
    return BASE_RESTORE(reference, horizon, rules, evidence=evidence)


class Renewal(prior.Renewal):
    def pair_wrapper(self, pair):
        previous = super().pair_wrapper(pair)

        def monitor(native, checked, baseline, policy, mode, order, score, floor):
            start, changed = self.world.spent, policy is not self.last
            result = previous(native, checked, baseline, policy, mode, order, score, floor)
            if isinstance(getattr(policy, 'base', None), feedback.Feedback):
                if changed:
                    self.last, self.through = policy, start
                self.active = checked, policy, score
            return result

        return monitor

    def probe(self, number, seed):
        if self.probe_pairs and self.active and isinstance(getattr(self.active[1], 'base', None), feedback.Feedback):
            return self.test_circuit(number, seed)
        return super().probe(number, seed)


def evaluate(design, identity, namespace, *, coherent=True):
    with patch.multiple(prior, variable_continuation=partial(collect, coherent=coherent), restore=restore, Renewal=Renewal,
                        DECLARED_ROUTES=(*prior.DECLARED_ROUTES, TAG)):
        return prior.evaluate(design, identity, namespace, use_signal=True)
