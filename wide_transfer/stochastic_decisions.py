"""Renew checked stochastic proposals and identify new command effects after drift."""

from functools import partial
from math import log
from statistics import mean

from online_split_audit import log_evidence, lower_mean
from online_study.experiment import identifier
from online_study.learning import Controller, Representation
from wide_transfer.core import episode
from wide_transfer.envelope_audit_development import normalized_audit
from wide_transfer.envelope_learner import run as run_envelope
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.spatial_controller import SpatialController
from wide_transfer.stochastic_controller import ResponsePolicy
from wide_transfer.stochastic_fit import StochasticFit
from wide_transfer.stochastic_renewal import initialize, paired_repair, recollect
from wide_transfer.structured_decisions import (IMPROVEMENT_LEASES, TARGET_FRACTION, build_bank, learn_trial,
                                                  paired_improvement, rollover, screen)
from wide_transfer.transport_learner import CheckedTrials, EnvelopeBreach, archive, empty_proof, repair_proposal


def run(environment, seed, budget, schedule=BUDGET, fit_factory=None):
    interface = environment.interface
    if not interface.can_preserve_retreat:
        return run_envelope(environment, seed, budget, schedule)
    if fit_factory is None:
        fit_factory = partial(StochasticFit, previous={}, require_fresh=True)
    horizon = interface.horizon
    reference = Controller(Representation(), interface.fallback)
    checked = CheckedTrials(environment)
    target_return = interface.fixed_retreat + TARGET_FRACTION * (1 - interface.fixed_retreat)
    incumbent = active = model = initial = None
    records, cycles, tickets, alarms = {}, [], [], []
    responses, watch = {}, None
    attempt, leases, contract_ok, repair = 0, 0, True, False
    response_edit, reward_edit = False, False

    def save(policy):
        record = policy.record()
        sha = identifier(record)
        records.setdefault(sha, record)
        return sha

    def certify(candidate, end):
        nonlocal attempt
        attempt += 1
        proof = normalized_audit(environment, candidate, reference, end, attempt, 0.0)
        if proof["reason"] == "unverified_envelope" and proof["alarm"] is not None:
            raise EnvelopeBreach
        return proof

    def reopen(candidate, proof, limit):
        if isinstance(candidate.base, ResponsePolicy):
            watcher, alarm = initialize(checked, candidate, limit, f"response-rate:{seed}:{attempt}")
            if alarm:
                alarms.append(dict(time=alarm[0], reward_only=alarm[1], stage="calibration_guard"))
                proof = dict(proof, bound=0.0, alarm=alarm, reason="guard")
            return proof, {}, watcher
        return proof, archive(environment, candidate, limit), None

    def map_replacement(candidate, proof, end):
        nonlocal attempt
        replacement = recollect(checked, candidate, end, f"response-map:{seed}:{attempt}")
        if replacement is None:
            return None, None
        if proof["bound"] > 0:
            attempt += 1
            independent_end = end - 2 * (horizon + 1) - 8
            if not paired_repair(checked, replacement, candidate, independent_end, attempt):
                return replacement, None
        return replacement, certify(replacement, min(end, environment.spent + schedule.renew))

    def finish(start, name, candidate, proof, bank, scores, first_trial, extra=None):
        key = save(candidate if candidate is not None else reference)
        traces = model.trials[first_trial:] if model is not None else ()
        row = dict(bank={tag: save(policy) for tag, policy in bank.items()}, start=start, finish=environment.spent,
                   policy=key, selected=name, screen=scores, retained=0, proof=proof,
                   goals=sum(t.returned > interface.fixed_retreat for t in traces),
                   states=len(model.explore.compact.states) if model is not None else 0,
                   forecast=None, fit_interactions=environment.spent - start)
        cycles.append(dict(row, **(extra or {})))
        return key

    def prepare(start, end, first, challenger=False):
        nonlocal model
        used = len(model.trials) if model is not None else 0
        if model is None:
            model = fit_factory(interface, f"{seed}:{len(cycles)}", interface.fixed_retreat)
        allocation = schedule.fit if first else schedule.repair_fit
        reserve = min((end - start) // 2, max(384, 6 * (horizon + 1) + 2 * schedule.reference_trials))
        fit_end = max(environment.spent, end - reserve)
        def proposals():
            bank = build_bank(model)
            if incumbent is not None and not challenger:
                bank["incumbent"] = incumbent
                del bank["partial_pool"]
            return bank

        training_end = min(fit_end, environment.spent + allocation)
        if challenger and incumbent is not None:
            cap = horizon + 1
            while environment.spent + 2 * cap <= training_end:
                trial = episode(checked, training_end, incumbent)
                if trial.alarm:
                    break
                learn_trial(model, trial, interface.fallback)
                model.advance(checked, min(training_end, environment.spent + cap), effort=cap)
        model.advance(checked, training_end, effort=allocation)
        if isinstance(model, StochasticFit) and model.require_fresh:
            model.calibrate(checked, fit_end)
        bank = proposals()
        while environment.spent < fit_end and not any(
                policy.action(policy.representation.start(obs), horizon) != policy.fallback
                for policy in bank.values() for obs in model.state.starts):
            model.advance(checked, min(fit_end, environment.spent + schedule.increment), effort=schedule.increment // 2)
            bank = proposals()
        choice, scores = screen(checked, bank, end - horizon - 9, schedule)
        return used, bank, choice, scores

    def try_upgrade(start, end):
        nonlocal attempt, incumbent, active, responses, watch
        if end - start < 4 * (horizon + 1) + 32:
            return
        used, bank, choice, scores = prepare(start, end, False, challenger=True)
        candidate = bank[choice]
        proof = empty_proof("no_paired_improvement")
        bound = 0.0
        if save(candidate) != save(incumbent):
            attempt += 1
            bound = paired_improvement(checked, candidate, incumbent, end - horizon - 9, attempt)
            if bound > 0:
                proof = certify(candidate, end)
            if proof["bound"] > 0:
                cache_end = min(end, environment.spent + schedule.renew)
                proof, new_archive, new_watch = reopen(candidate, proof, cache_end)
                if proof["bound"] > 0:
                    responses, watch = new_archive, new_watch
                    incumbent, active = candidate, proof
        finish(start, choice, candidate, proof, bank, scores, used, dict(upgrade=True, paired_bound=bound))

    while environment.spent < budget:
        if not contract_ok or budget - environment.spent < horizon + 3:
            episode(environment, budget, reference)
            continue
        start = environment.spent
        first = not cycles
        end = min(budget, schedule.initial if first else start + schedule.repair_total)
        try:
            if active is not None and (leases < IMPROVEMENT_LEASES or mean(active["returns"]) >= target_return):
                trials, event = [], None
                expiry = min(budget, environment.spent + schedule.lease)
                floor = max(interface.fixed_retreat, mean(active["returns"]) - 0.15)
                absent = 1 - lower_mean([1 - value for value in active["missing"]], 0.01)
                try:
                    while environment.spent + horizon + 1 <= expiry:
                        trial = episode(checked, expiry, incumbent)
                        trials.append(trial)
                        if trial.alarm:
                            event = dict(time=trial.alarm[0], reward_only=trial.alarm[1], stage="guard")
                            break
                        if watch is not None and watch.alarm(trial):
                            event = dict(time=environment.spent, reward_only=False, stage="response_frequency")
                            break
                        losses = [1 - item.returned for item in trials]
                        missing = [float(incumbent.representation.start(item.observation) not in incumbent.table)
                                   for item in trials]
                        if log_evidence(losses, 1 - floor) > -log(0.01) or log_evidence(missing, absent) > -log(0.01):
                            event = dict(time=environment.spent, reward_only=False, stage="distribution")
                            break
                finally:
                    tickets.append(dict(policy=save(incumbent), start=start, end=environment.spent,
                                        returns=[trial.returned for trial in trials]))
                if event or not trials:
                    active, model, watch, repair = None, None, None, True
                    reward_edit = bool(event and event["reward_only"])
                    response_edit = bool(event and not reward_edit and event["stage"] in ("guard", "response_frequency"))
                    if event:
                        alarms.append(event)
                else:
                    attempt += 1
                    active = rollover(trials, incumbent, interface, attempt)
                    if active is None:
                        alarms.append(dict(time=environment.spent, reward_only=False, stage="return"))
                        model, watch, repair = None, None, True
                        response_edit, reward_edit = False, False
                    else:
                        cycles.append(dict(renewal=True, start=start, finish=environment.spent, policy=save(incumbent), proof=active))
                        if model is None:
                            model = fit_factory(interface, f"{seed}:renewal:{len(cycles)}", interface.fixed_retreat)
                        for trial in trials:
                            learn_trial(model, trial, interface.fallback)
                leases += 1
            elif active is not None:
                try_upgrade(start, min(end, start + schedule.renew))
                leases = 0
            else:
                candidate, proof, choice = None, empty_proof("no_candidate"), "compact"
                bank, scores, used = {}, {}, 0
                if repair:
                    candidate, choice = incumbent, "incumbent"
                    if incumbent is not None:
                        bank[choice] = candidate
                        proof = certify(candidate, min(end, environment.spent + schedule.lease))
                        if isinstance(incumbent.base, SpatialController) and not reward_edit and (response_edit or proof["bound"] <= 0):
                            proposal, new_proof = map_replacement(candidate, proof, end)
                            if proposal is not None:
                                bank["response_rekey"] = proposal
                            if new_proof and new_proof["bound"] > 0:
                                candidate, choice, proof = proposal, "response_rekey", new_proof
                        elif proof["bound"] <= 0:
                            proposal = repair_proposal(environment, incumbent, responses, end)
                            if proposal is not None:
                                candidate, choice = proposal, "transport"
                                bank[choice] = candidate
                                proof = certify(candidate, min(end, environment.spent + schedule.renew))
                repair, response_edit, reward_edit = False, False, False
                if proof["bound"] <= 0 and environment.spent < end:
                    used, fitted, choice, scores = prepare(start, end, first)
                    bank.update(fitted)
                    candidate = fitted[choice]
                    proof = certify(candidate, end)
                if proof["bound"] > 0 and (candidate is not incumbent or isinstance(candidate.base, ResponsePolicy)):
                    proof, responses, watch = reopen(candidate, proof, min(end, environment.spent + schedule.renew))
                    if proof["bound"] <= 0:
                        model, repair = None, incumbent is not None
                finish(start, choice, candidate, proof, bank, scores, used)
                if proof["bound"] > 0:
                    incumbent, active, leases = candidate, proof, 0
                if first:
                    if active is not None:
                        try_upgrade(environment.spent, end)
                        initial = save(incumbent)
                    while environment.spent < min(budget, schedule.initial):
                        episode(environment, min(budget, schedule.initial), reference)
        except EnvelopeBreach:
            contract_ok = False
            alarms.append(dict(time=environment.spent, reward_only=False, stage="envelope"))
            if first and not cycles:
                finish(start, "compact", reference, empty_proof("unverified_envelope"), {"compact": reference}, {}, 0)
        if not contract_ok:
            active = None
        if environment.spent == start and environment.spent < budget:
            episode(environment, budget, reference)

    return dict(initial=initial, records=records, cycles=cycles, tickets=tickets, alarms=alarms,
                spent=environment.spent, blocked=environment.blocked)
