"""Repair a guarded controller by revalidating its return and action responses."""

from online_study.experiment import identifier
from online_study.learning import Controller, Representation
from wide_transfer.action_repair import RemappedPolicy, ResponseProbe, action_support
from wide_transfer.core import episode
from wide_transfer.envelope_learner import DeadlineController, lease, refresh, run as run_envelope, seek
from wide_transfer.evidence_budget import BUDGET, audit
from wide_transfer.staged_action_repair import DOSES, INCUMBENT_ALLOWANCE, tolerant_map
from wide_transfer.typed_learner import refill
from wide_transfer.typed_portfolio import restore as restore_typed


class Translated(RemappedPolicy):
    def record(self):
        return dict(transport=self.base.record(), mapping=sorted(self.mapping.items()), fallback=self.fallback, rows=[])


def restore(record, horizon):
    if "deadline" in record:
        return DeadlineController(restore(record["deadline"], horizon))
    if "transport" in record:
        return Translated(restore(record["transport"], horizon), dict(record["mapping"]))
    return restore_typed(record, horizon)


def used_actions(record):
    if "deadline" in record:
        return used_actions(record["deadline"])
    if "transport" in record:
        mapping = dict(record["mapping"])
        return {mapping.get(action, action) for action in used_actions(record["transport"])}
    return action_support(record)


class EnvelopeBreach(Exception):
    """An observed protected action contradicts the declared outcome floor."""


class CheckedTrials:
    def __init__(self, environment):
        self.environment = environment
        self.interface = environment.interface
        self.remaining = 0

    @property
    def spent(self):
        return self.environment.spent

    def reset(self):
        self.remaining = self.interface.horizon
        return self.environment.reset()

    def step(self, action):
        executed, result = self.environment.step(action)
        if executed == self.interface.fallback:
            valid = result.done and result.reward == self.interface.fixed_retreat
        elif result.done:
            valid = self.remaining == 1 or result.reward >= self.interface.early_exit_floor
        else:
            valid = result.reward == 0
        self.remaining -= 1
        if not valid:
            self.environment.truncate()
            raise EnvelopeBreach
        return executed, result

    def truncate(self):
        self.environment.truncate()


def response_batches(environment, actions, end, doses=DOSES):
    checked = CheckedTrials(environment)
    first, second = ResponseProbe(checked, actions), ResponseProbe(checked, actions)
    dose = 0
    for limit in doses:
        if environment.spent + 4 * len(actions) * (limit - dose) > end:
            break
        first.add(limit - dose)
        second.add(limit - dose)
        dose = limit
        yield limit, first.profiles(), second.profiles()


def archive(environment, policy, end):
    actions = sorted(used_actions(policy.record()))
    if not actions:
        return {}
    return {dose: (fit, check) for dose, fit, check in response_batches(environment, actions, end)}


def repair_proposal(environment, policy, past, end):
    interface = environment.interface
    available = tuple(a for a in interface.protected if a != interface.fallback and a in interface.deployment)
    if not past or len(past[min(past)][0]) > len(available):
        return None
    reserve = 128 + 4 * (environment.interface.horizon + 1)
    for dose, fit, check in response_batches(environment, available, end - reserve, sorted(past)):
        old_fit, old_check = past[dose]
        mapping = tolerant_map(old_fit, old_check, fit, check)
        if mapping is not None:
            return DeadlineController(Translated(policy.base, mapping))
    return None


def empty_proof(reason):
    return dict(bound=0.0, upper=1.0, returns=[], reference=[], alarm=None, reason=reason, missing=[])


def run(environment, seed, budget, schedule=BUDGET):
    interface = environment.interface
    if not interface.can_preserve_retreat:
        return run_envelope(environment, seed, budget, schedule)
    horizon = interface.horizon
    reference = Controller(Representation(), interface.fallback)
    model = previous = proof = initial = None
    cycles, tickets, alarms, records = [], [], [], {}
    retained, past = (), {}
    repair, attempt, contract_ok = False, 0, True

    def save(policy):
        record = policy.record()
        key = identifier(record)
        records.setdefault(key, record)
        return key

    def certify(policy, limit):
        nonlocal attempt
        if policy is None:
            return empty_proof("no_candidate")
        attempt += 1
        return audit(CheckedTrials(environment), policy, reference, limit, schedule.reference_trials, attempt)

    while environment.spent < budget:
        if not contract_ok or budget - environment.spent < horizon + 3:
            episode(environment, budget, reference)
            continue
        start = environment.spent
        if proof is not None:
            returns, alarm = lease(environment, previous, budget, schedule, proof)
            tickets.append(dict(policy=save(previous), start=start, end=environment.spent, returns=returns))
            if alarm:
                alarms.append(alarm)
                contract_ok = alarm["stage"] != "envelope"
                retained = tuple(model.trials) if alarm["reward_only"] and model else ()
                model = None
            attempt += bool(returns and alarm is None)
            proof = refresh(returns, proof, attempt) if returns and alarm is None else None
            if proof is not None:
                cycles.append(dict(renewal=True, start=start, finish=environment.spent,
                                   policy=save(previous), proof=proof))
            repair = proof is None
            if environment.spent == start and environment.spent < budget:
                episode(environment, budget, reference)
            continue

        first = not cycles
        end = min(budget, schedule.initial if first else start + schedule.repair_total)
        checked, candidate, name, bank, screen = empty_proof("no_candidate"), None, None, {}, {}
        evidence = dict(goals=0, states=0, forecast=None, fit_interactions=0)
        response_tests = []
        try:
            if repair and previous is not None:
                name, candidate = "incumbent", previous
                bank[name] = candidate
                checked = certify(candidate, min(end, environment.spent + INCUMBENT_ALLOWANCE))
                response_tests.append(dict(candidate=name, proof=checked))
                if checked["bound"] <= 0:
                    proposal = repair_proposal(environment, previous, past, end)
                    if proposal is not None:
                        name, candidate = "transport", proposal
                        bank[name] = candidate
                        checked = certify(candidate, min(end, environment.spent + schedule.renew))
                        response_tests.append(dict(candidate=name, proof=checked))
            repair = False
            if checked["bound"] <= 0 and environment.spent < end:
                if model is None:
                    model = refill(environment, f"{seed}:{len(cycles)}", end, reference, retained)
                fitted, name, screen, evidence, contract_ok = seek(environment, model, previous, end, schedule,
                                                                    first, model.state.reference == interface.fixed_retreat)
                bank.update(fitted)
                if not contract_ok:
                    raise EnvelopeBreach
                candidate = fitted[name] if name is not None else None
                checked = certify(candidate, end)
            if checked["bound"] > 0 and candidate is not previous:
                past = archive(environment, candidate, end)
        except EnvelopeBreach:
            contract_ok = False
            checked = empty_proof("unverified_envelope")
            alarms.append(dict(time=environment.spent, reward_only=False, stage="envelope"))

        key = save(candidate if candidate is not None else reference)
        cycles.append(dict(bank={label: save(policy) for label, policy in bank.items()}, start=start,
                           finish=environment.spent, policy=key, selected=name or "compact", screen=screen,
                           retained=len(retained), proof=checked, response_tests=response_tests, **evidence))
        if checked["alarm"]:
            time, reward_only = checked["alarm"]
            alarms.append(dict(time=time, reward_only=reward_only, stage="audit"))
            retained = tuple(model.trials) if reward_only and model else ()
            model = None
        if checked["bound"] > 0:
            previous, proof = candidate, checked
        if first:
            while environment.spent < min(budget, schedule.initial):
                episode(environment, min(budget, schedule.initial), reference)
            initial = key if proof is not None else None
        if environment.spent == start and environment.spent < budget:
            episode(environment, budget, reference)

    return dict(initial=initial, records=records, cycles=cycles, tickets=tickets, alarms=alarms,
                spent=environment.spent, blocked=environment.blocked)
