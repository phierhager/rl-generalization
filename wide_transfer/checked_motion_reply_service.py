"""Share the protected live service across checked motion and checked reply programs."""

from wide_transfer import checked_reply_composition_service as replies
from wide_transfer import motion_chart_transport_service as charts


def restore(reference, horizon, rules, *, evidence=False):
    if rules[0][0][0] in charts.ADDITIONAL:
        return charts.restore_motion(reference, horizon, rules, evidence=evidence)
    return replies.restore(reference, horizon, rules, evidence=evidence)


def run(*args, fast_archive=False, **kwargs):
    with charts.configured(fast_archive=fast_archive):
        return replies.run(*args, **kwargs)
