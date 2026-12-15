"""Separate program search priority from adaptive latent reply repair."""

from contextlib import ExitStack
from functools import partial
from unittest.mock import patch

from wide_transfer import adaptive_reply_refresh_development as adaptive
from wide_transfer import checked_program_return_screen as programs
from wide_transfer import prefix_program_priority_development as priority


REFERENCE, PROGRAM, REPLY, PRIMARY = 'previous_protected_service', 'ordered_programs', 'adaptive_reply_repair', 'evidence_priority'
ARMS = REFERENCE, PROGRAM, REPLY, PRIMARY
NAMESPACE = 'held-out-ordered-programs-and-adaptive-reply-repair'


def evaluate(design, identity, arm, namespace):
    stats = dict(attempts=0, contradictions=0, empty_frame_stops=0, recheck_charge=0,
                 fresh_nominations=0, survey_resets=0, binding_screen_resets=0,
                 first_survey_supported=0, extended_survey_supported=0)
    with ExitStack() as active:
        if arm in (REPLY, PRIMARY):
            recheck = partial(adaptive.prior.sequential, stop_without_frame=True, stats=stats)
            collect = partial(adaptive.collect, arm=adaptive.ARMS[-1], stats=stats)
            active.enter_context(patch.multiple(adaptive.replies, still_supported=recheck, collect=collect))
            active.enter_context(patch.object(programs, 'BASE_COLLECT', collect))
        if arm in (PROGRAM, PRIMARY):
            result = priority.evaluate(design, identity, priority.PROTECTED_SCHEDULE, namespace)
        else:
            result = programs.evaluate(design, identity, programs.BASE, namespace)
    trace, = result['arms'].values()
    if not trace.get('refused'):
        trace['adaptive_reply_refresh'] = stats
    return result


def compare(design, identity, *, namespace=NAMESPACE):
    shared, arms = None, {}
    for arm in ARMS:
        result = evaluate(design, identity, arm, namespace)
        arms[arm], = result.pop('arms').values()
        if shared is not None and shared != result:
            raise ValueError('the four fixed portfolios must share the same registered clocks')
        shared = result
    return dict(shared, arms=arms)
