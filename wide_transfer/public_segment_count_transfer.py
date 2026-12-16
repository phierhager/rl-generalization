"""Acquire, adapt and recheck controllers that count public events."""

from random import Random
from statistics import mean
from unittest.mock import patch

from wide_transfer import public_cue_segment_count_engineering as counts
from wide_transfer import public_cue_transfer as cue


ROLE_RESETS, CONFIRMATIONS, ARCHIVE_LIMIT = 12, 4, 36
RENEWAL_PERIOD, RENEWAL_CHECKS, REPAIR_REPEATS = 6144, 2, 6
FULL_REPEATS = 16
ORIGINAL_RESTORE = cue.restore
ADMISSION = cue.service.admission


def restore(reference, horizon, rules, *, evidence=False):
    if rules[0][0][0] != counts.TAG:
        return ORIGINAL_RESTORE(reference, horizon, rules, evidence=evidence)
    controller = counts.CounterPolicy(reference, rules[0][0][2], evidence)
    return cue.base.DeadlineController(controller)


def preferred_order(bank, prior, seed):
    markers, commands = map(dict, prior[0][0][2])
    ranked = list(bank)
    Random(f'{seed}:archived-counts').shuffle(ranked)

    def priority(rules):
        offered, binding = map(dict, rules[0][0][2])
        preserved = sum(command == binding.get(word) for word, command in commands.items())
        changed = sum(abs(left - right) for word in markers.keys() & offered.keys()
                      for left, right in zip(markers[word], offered[word], strict=True))
        return rules != prior, -preserved, changed

    return sorted(ranked, key=priority)


def archive_candidate(trials, reference, candidates, prior, gain, seed):
    if gain <= 0.:
        return (), 0
    threshold = cue.PRIOR_FRACTION * gain
    checked = 0
    for rules in preferred_order(candidates, prior, seed)[:ARCHIVE_LIMIT]:
        if trials.available() < CONFIRMATIONS + 1:
            break
        checked += 1
        policy = restore(reference, trials.span - 1, rules, evidence=True)
        first = trials.sample(policy, 'archived_count_screen')
        if first is None:
            break
        if first[1] - trials.floor < threshold:
            continue
        fresh = trials.gather(policy, CONFIRMATIONS, 'archived_count_query')
        if len(fresh) != CONFIRMATIONS:
            break
        if mean(raw for _, raw in fresh) - trials.floor >= threshold:
            return rules, checked
    return (), checked


def joint_bank(paths, commands, seed):
    roles = counts.observed_roles(paths, pooled=True)
    compositions = counts.counter_bank(roles, commands)
    pairs = cue.cue.cue_pairs(paths)
    memory = [cue.rules_for(spec) for spec in cue.cue.proposals(pairs, commands, True)]
    if not compositions:
        return memory, roles, pairs
    count_quota = cue.SEARCH // 2 if memory else cue.SEARCH
    if len(compositions) > count_quota:
        selected = Random(f'{seed}:count-candidates').sample(range(len(compositions)), count_quota)
        compositions = [compositions[index] for index in sorted(selected)]
    memory_quota = cue.SEARCH - len(compositions)
    if len(memory) > memory_quota:
        selected = Random(f'{seed}:cue-candidates').sample(range(len(memory)), memory_quota)
        memory = [memory[index] for index in sorted(selected)]
    return (*memory, *compositions), roles, pairs


class Learner(cue.Learner):
    def __init__(self, *args, use_archive, **kwargs):
        super().__init__(*args, **kwargs)
        self.use_archive = use_archive
        self.count_archive = None
        self.rebound = ()

    def admitted(self, candidate, proof, ordinary, floor):
        super().admitted(candidate, proof, ordinary, floor)
        rules = candidate[2]
        self.count_archive = None
        if rules[0][0][0] == counts.TAG:
            values = [raw for mode, raw, _, _ in proof['entry_evidence'] if mode == ordinary]
            self.count_archive = rules, mean(values) - floor

    def fit_reports(self, trials, reference, capability, seed):
        if self.report.previous is not None:
            return super().fit_reports(trials, reference, capability, seed)
        commands, active = self.ready_commands(reference, capability)
        reserve = len(cue.pressure_schedule(capability, seed))
        allowance = cue.SOURCE + cue.SEARCH + cue.REFINE + reserve
        if 2 <= len(active) <= 6 and trials.available() >= allowance:
            if self.neutral(trials, commands, seed, reference, cue.SOURCE):
                bank, roles, pairs = joint_bank(self.source_paths, active, seed)
                rules = cue.select(trials, reference, seed, bank, cue.SEARCH, cue.REFINE)
                if rules:
                    details = dict(route=rules[0][0][0], role='cold', pairs=pairs, segment_roles=roles,
                                   proposals=len(bank))
                    return cue.previous.proposal(rules), details
            if not trials.clean:
                return (), dict(route=counts.TAG, role='invalid_source')
        return cue.ORIGINAL_LEARNER.fit_reports(self, trials, reference, capability, seed)

    def fit(self, world, reference, capability, deadline, seed, floor, score):
        self.rebound = ()
        if not self.use_archive or self.count_archive is None or self.renewal.failed:
            return super().fit(world, reference, capability, deadline, seed, floor, score)
        previous, gain = self.count_archive
        start = world.spent
        trials = cue.previous.Trials(world, capability, deadline, floor, score)
        commands, active = self.ready_commands(reference, capability)
        roles, rules, checked = (), (), 0
        if trials.available() >= ROLE_RESETS + CONFIRMATIONS + 1:
            with patch.object(world, 'discovery_scope', True):
                if self.neutral(trials, commands, seed, reference, ROLE_RESETS):
                    roles = counts.observed_roles(self.source_paths, pooled=True, expected=ROLE_RESETS)
                    proposals = counts.counter_bank(roles, active)
                    rules, checked = archive_candidate(trials, reference, proposals, previous, gain, seed)
        if rules:
            self.rebound = rules
            options, status = cue.previous.proposal(rules), 'complete'
            details = dict(route=counts.TAG, count_archive='rebound', source=())
        elif trials.clean:
            options, status, details = super().fit(world, reference, capability, deadline, seed, floor, score)
            details['count_archive'] = 'unresolved'
        else:
            options, status = (), 'mode_mismatch'
            details = dict(route=counts.TAG, count_archive='invalid_source', source=())
        evidence = (*trials.receipts, *details['source'])
        charge = world.spent - start
        if sum(entry[2] for entry in evidence) != charge or world.spent > deadline or world.discovery_scope:
            raise ValueError('charge every authenticated count fit and restore operational reset scope')
        details.update(source=evidence, start=start, fit_charge=charge, archive_queries=checked,
                       archive_roles=roles)
        return options, status, details


class CountRenewal(cue.Renewal):
    def __init__(self, world, seed, extend):
        super().__init__(world, seed, extend)
        self.last = None
        self.through = None

    def pair_wrapper(self, pair):
        standard = super().pair_wrapper(pair)

        def collect(native, checked, reference, policy, mode, order, score, floor):
            start = self.world.spent
            result = standard(native, checked, reference, policy, mode, order, score, floor)
            if isinstance(getattr(policy, 'base', None), counts.CounterPolicy):
                if policy is not self.last:
                    self.last, self.through = policy, start
                self.active = checked, policy, score
            return result

        return collect

    def probe(self, number, seed):
        if self.active is None or self.active[1] is not self.last:
            return super().probe(number, seed)
        checked, policy, score = self.active
        if self.world.spent - self.through < RENEWAL_PERIOD:
            return None, False
        capability = self.world.pressure_capability()
        if capability is None or capability != self.capability:
            self.failed = True
            return 'mode_mismatch', False
        catalogue = capability.catalogue
        modes = [mode for mode in catalogue.names if mode != catalogue.ordinary]
        limit = cue.service.service.TOTAL
        if not modes or self.world.spent + RENEWAL_CHECKS * (checked.interface.horizon + 1) > limit:
            return None, False
        Random(f'{seed}:count-pressure').shuffle(modes)
        commands = frozenset(policy.base.offers.values()) - {policy.fallback, capability.substitute}
        trials = cue.previous.Trials(self.world, capability, limit, self.world.baseline, score)
        for offset in range(RENEWAL_CHECKS):
            mode = modes[(number * RENEWAL_CHECKS + offset) % len(modes)]
            start = self.world.spent
            receipt = cue.sequence_probe(trials, policy, mode, commands)
            self.records.append((start, self.world.spent, *receipt))
            _, _, raw, charge, valid = receipt
            if start + charge != self.world.spent or self.world.discovery_scope:
                raise ValueError('count renewal must charge an independent exact-policy reset')
            self.through = self.world.spent
            if not valid:
                self.failed = True
                return 'mode_mismatch', True
            if raw < trials.floor:
                return 'sequence_pressure_loss', True
        return None, True


def run(world, reference, seed, floor, score, *, archive, renew):
    """Preserve the cue service and its first-loss allocation for all routes."""
    learner = None
    original_admit, original_verify = ADMISSION.short_admission, ADMISSION.verify_admission

    def build(*args, **kwargs):
        nonlocal learner
        learner = Learner(*args, use_archive=archive, **kwargs)
        return learner

    def certify(native, checked, reference, capability, proposal, retreat, scorer, current_seed, *, reset):
        current_rebind = learner is not None and proposal[2] == learner.rebound
        repeats = REPAIR_REPEATS if renew and current_rebind else FULL_REPEATS
        with patch.object(ADMISSION.admission, 'RESET_REPEATS', repeats):
            ticket, receipt = original_admit(native, checked, reference, capability, proposal, retreat, scorer,
                                            current_seed, reset=reset)
        if repeats != FULL_REPEATS:
            receipt['count_entry_repeats'] = repeats
        return ticket, receipt

    def verify(receipt, *args):
        repeats = receipt.get('count_entry_repeats', FULL_REPEATS)
        with patch.object(ADMISSION.admission, 'RESET_REPEATS', repeats):
            original_verify(receipt, *args)

    runtime = dict(Learner=build, restore=restore)
    if renew:
        runtime['Renewal'] = CountRenewal
    with (patch.multiple(cue, **runtime),
          patch.multiple(ADMISSION, short_admission=certify, verify_admission=verify)):
        return cue.run(world, reference, seed, floor, score, memory=True, reuse=True, challenge=True)
