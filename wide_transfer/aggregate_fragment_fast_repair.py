"""Screen small transformations of an archived fragment decision before refitting."""

from dataclasses import astuple
from functools import partial
from itertools import product
from statistics import mean

from wide_transfer import aggregate_fragment_credit as fragments
from wide_transfer import aggregate_fragment_service as service
from wide_transfer import cyclic_motion_service as cycle


def transformations(model, plan, commands, idle):
    _, mapping = model[0][0][2]
    actions = tuple(action for action in commands if action not in (idle, plan.latch))
    if len(mapping) != len(plan.cues) or len(actions) != 2:
        return []
    reverse = dict(zip(actions, reversed(actions), strict=True))
    ordered = tuple(fragment for _, fragment in mapping)
    bank = {}
    for adjustment, reverse_cues, swap_commands in product((0, 1, -1, 2, -2), (False, True), (False, True)):
        history = ordered[::-1] if reverse_cues else ordered
        translated = []
        for action, duration in history:
            if action is None:
                translated.append(fragments.REFERENCE)
            elif action in reverse and 1 <= duration + adjustment <= min(fragments.MAX_PULSE, plan.period - 2):
                translated.append((reverse[action] if swap_commands else action, duration + adjustment))
            else:
                break
        if len(translated) == len(plan.cues):
            rules = astuple(plan), tuple(zip(plan.cues, translated, strict=True))
            bank[(((fragments.TAG, 'aggregate', rules), ()),)] = None
    return list(bank)


class Learner(service.Learner):
    def admitted(self, candidate, proof, ordinary, floor):
        super().admitted(candidate, proof, ordinary, floor)
        self.verified_fragment_gain = None
        if candidate[2][0][0][0] == fragments.TAG:
            evidence = [raw - floor for mode, raw, _, _ in proof['entry_evidence'] if mode == ordinary]
            self.verified_fragment_gain = mean(evidence) if evidence else None

    def rebind_fragments(self, trials, reference, plan, prior, commands, idle, seed):
        preserved = .94 * (self.verified_fragment_gain or 0.)
        threshold = trials.floor + max(preserved, .80 * (1. - trials.floor))
        for rules in transformations(prior, plan, commands, idle):
            if trials.available() < service.CHECK or not trials.clean:
                break
            policy = service.restore(reference, trials.span - 1, rules, evidence=True)
            first = trials.sample(policy, 'archive_fragment_binding')
            if first is None:
                break
            if first[1] < threshold:
                continue
            evidence = trials.gather(policy, service.CHECK - 1, 'archive_fragment_validation')
            if len(evidence) == service.CHECK - 1 and mean((first[1], *(raw for _, raw in evidence))) >= threshold:
                return rules
        return super().rebind_fragments(trials, reference, plan, prior, commands, idle, seed)


run = partial(cycle.run, learner=Learner, renewal=service.Renewal, controller=service.restore)
