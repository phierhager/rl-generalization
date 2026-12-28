"""Keep literal continuation sampling when the coherent policy has no eligible state."""

from unittest.mock import patch

from wide_transfer import checked_coherent_event_service as prior


LEARN = prior.development.learn
FALLBACK_STAGE = 'opportunity_literal_continuations'


def learn(trials, reference, trigger, scouts, commands, idle, seed):
    eligible = prior.development.scout_contexts(scouts, trigger, commands, idle, trials.floor)
    if eligible:
        return LEARN(trials, reference, trigger, scouts, commands, idle, seed)
    explorer = prior.prior.continuation.EventPreview(reference, trigger, None, commands=commands,
                                                      seed=f'{seed}:event-continuations')
    actor = prior.prior.trajectory.DeadlineController(explorer)
    traces = trials.gather(actor, trials.available(), FALLBACK_STAGE)
    return (), traces, dict(eligible=0, winning_tables=0, nominations=0)


def evaluate(design, identity, namespace):
    with patch.object(prior.development, 'learn', learn):
        return prior.evaluate(design, identity, namespace, coherent=True)
