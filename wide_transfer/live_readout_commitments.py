"""Place report-grounded commitments inside the protected online repair loop."""

from unittest.mock import patch

from wide_transfer import compact_readout_development as compact
from wide_transfer import live_readout_decision_development as live
from wide_transfer import readout_commitment_search as search
from wide_transfer import readout_response_window as window
from wide_transfer import readout_sparse_policy_development as sparse
from wide_transfer import readout_timing_repair as timing


CONTROL, PRIMARY = search.ARMS[0], 'restricted_commands'
ARMS = CONTROL, PRIMARY


def control(reference, horizon, rules, *, evidence=False):
    with patch.object(compact, 'RequestReadout', sparse.SpreadReplies):
        return live.control(reference, horizon, rules, evidence=evidence)


def build(arm, model, world, reference, capability, deadline, seed, floor, score):
    start = world.spent
    rules, evidence = search.propose(world, reference, seed, arm, deadline=deadline, score=score)
    resets = (*evidence.get('discovery', ()), *evidence.get('ownership', ()),
              *(receipt[1:] for receipt in evidence.get('receipts', ())))
    if world.spent-start != sum(charge for _, charge, _ in resets):
        raise ValueError('all commitment discovery and selection reset charges must be retained')
    invalid = any(not verified or raw < floor for raw, _, verified in resets)
    options = ((0., compact.TAG, rules),) if rules and not invalid else ()
    return options, 'mode_mismatch' if invalid else 'complete', dict(
        start=start, global_charge=0, scope_charge=0, fit_charge=world.spent-start,
        compact=dict(evidence, resets=resets))


def run(world, reference, seed, floor, score, arm, **kwargs):
    with (patch.object(compact, 'RequestReadout', sparse.SpreadReplies),
          patch.multiple(live, build=build, ARCHIVE=timing.Repair)):
        return window.BASE_RUN(world, reference, seed, floor, score, arm, **kwargs)
