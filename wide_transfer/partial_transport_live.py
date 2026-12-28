"""Try bounded feedback substitutions during checked response repair."""

from functools import partial
from unittest.mock import patch

from wide_transfer import checked_progress_live
from wide_transfer import motion_portfolio_learner as motion
from wide_transfer.core import select
from wide_transfer.decision_switch_audit import compare
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.live_response_learner import ARMS, save
from wide_transfer.partial_transport_policy import DOSES, PartialResponse
from wide_transfer.protected_monitor_development import actions_to_probe
from wide_transfer.public_response_fit import balanced_probes
from wide_transfer.public_response_learner import fit_offer
from wide_transfer.public_response_policy import RecordedResponse
from wide_transfer.response_transport_development import trajectories, transport
from wide_transfer.response_transport_live_development import PROBES
from wide_transfer.transport_learner import EnvelopeBreach, empty_proof


ARMS_REPAIR = ("whole_response", "partial_response")
INCUMBENT = "checked_incumbent"


def challenge(world, learned, reference, seed, end, attempt, incumbent, *, use_partial):
    start, interface = world.spent, world.interface
    cap = interface.horizon + 1
    archive = balanced_probes(world, tuple(actions_to_probe(interface)), seed, start + PROBES)
    probe_cost = world.spent - start
    folds = trajectories(archive, incumbent.base) if archive else []
    options, errors = {}, {}
    for name, dynamics in (("transport_commands", False), ("transport_dynamics", True)):
        policy, error = transport(incumbent.base, folds, dynamics)
        if policy is not None:
            options[name], errors[name] = policy, error
    if not options:
        key = save(learned, incumbent)
        learned["cycles"].append(dict(start=start, finish=world.spent, bank={"incumbent": key}, policy=key,
                                      selected="unchecked_transport", proof=empty_proof("no_checked_transport"),
                                      screen={}, goals=None, states=None, fit_interactions=probe_cost,
                                      response_transport=True, substitution_offered=(), substitution_comparison=None))
        return None, attempt

    proposed = min(errors, key=errors.__getitem__)
    options[INCUMBENT] = incumbent
    focus = min(8 * cap, (end - world.spent) // 3)
    doses = DOSES[:max(0, focus // cap - len(options))] if use_partial else ()
    for denominator in doses:
        options[f"partial_1_{denominator}"] = DeadlineController(
            PartialResponse(incumbent, options[proposed], interface.horizon, denominator))
    choice, scores = select(world, options, world.spent + focus)

    attempt += 1
    incumbent_proof = motion.certify(world, incumbent, reference, world.spent + (end - world.spent) // 3, attempt)
    chosen, proof, relative = INCUMBENT, incumbent_proof, None
    if choice != INCUMBENT:
        attempt += 1
        cutoff = world.spent + (end - world.spent) // 2 if incumbent_proof["bound"] > 0 else end
        updated_proof = motion.certify(world, options[choice], reference, cutoff, attempt)
        if updated_proof["bound"] > 0:
            if incumbent_proof["bound"] > 0:
                attempt += 1
                relative = compare(world, incumbent, options[choice], end, f"partial-response-switch:{seed}",
                                   attempt=attempt, stop_on_disagreement=True)
                if relative.paid_losses:
                    raise EnvelopeBreach
            if relative is None or relative.disagreement_time is not None:
                chosen, proof = choice, updated_proof

    policy = options[chosen]
    key = save(learned, policy)
    learned["cycles"].append(dict(start=start, finish=world.spent, bank={name: save(learned, p) for name, p in options.items()},
                                  policy=key, selected=chosen, proof=proof, screen=scores, goals=None, states=None,
                                  fit_interactions=probe_cost, response_transport=True, selected_for_audit=choice,
                                  substitution_offered=doses,
                                  substitution_comparison=vars(relative) if relative is not None else None))
    return ((policy, proof, key) if proof["bound"] > 0 else None), attempt


def repair(world, learned, reference, seed, end, effort, attempt, incumbent, *, use_partial):
    cap = world.interface.horizon + 1
    allowance = min(4096, (end - world.spent) // 2)
    if isinstance(incumbent.base, RecordedResponse) and allowance >= PROBES + max(768, 9 * cap):
        result, attempt = challenge(world, learned, reference, seed, world.spent + allowance, attempt,
                                    incumbent, use_partial=use_partial)
        if result is not None:
            return result, attempt
    if end - world.spent >= effort + max(768, 8 * cap):
        return fit_offer(world, learned, reference, seed, end, effort, attempt, incumbent)
    return None, attempt


def run(environment, seed, floor, arm=ARMS[1], *, repair_arm=ARMS_REPAIR[1]):
    if repair_arm not in ARMS_REPAIR:
        raise ValueError("unknown response repair arm")
    updated = partial(repair, use_partial=repair_arm == ARMS_REPAIR[1])
    with patch.object(checked_progress_live, "repair", updated):
        return checked_progress_live.run(environment, seed, floor, arm)
