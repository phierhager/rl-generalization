"""Acquire, challenge and rebind retained public cues inside the existing service."""

from hashlib import sha256
from random import Random
from statistics import mean
from unittest.mock import patch

from wide_transfer import evidence_selected_control as previous
from wide_transfer import evidence_selected_service as service
from wide_transfer import public_cue_memory as cue
from wide_transfer.reset_receipt_development import authenticated_reset


SOURCE, SEARCH, FINALISTS, REFINE = 24, 72, 3, 12
ROLE_CHECK, WARM_SEARCH, WARM_REFINE = 12, 16, 8
QUICK_REPEATS, CHALLENGE_REPEATS = 2, 2
CHALLENGE_PERIOD = 4096
ROLE_LIMIT, ROLE_MARGIN, PRIOR_FRACTION = .75, .08, .80
ORIGINAL_LEARNER, ORIGINAL_RESTORE = previous.Learner, previous.restore
base = previous.base


def restore(reference, horizon, rules, *, evidence=False):
    header = rules[0][0]
    if header[0] == cue.TAG:
        return base.DeadlineController(cue.Policy(reference, header[2], evidence))
    return ORIGINAL_RESTORE(reference, horizon, rules, evidence=evidence)


def rules_for(specification):
    return (((cue.TAG, 'retained', specification), ()),)


def select(trials, reference, seed, bank, quota, refine):
    if not bank or trials.available() < quota + refine:
        return ()
    policies = [restore(reference, trials.span - 1, rules, evidence=True) for rules in bank]
    rng = Random(f'{seed}:cue-query-order')
    pool = list(range(len(bank)))
    if len(pool) > quota:
        pool = rng.sample(pool, quota)

    def rank(indices, resets):
        copies, extra = divmod(resets, len(indices))
        schedule = indices * copies + rng.sample(indices, extra)
        rng.shuffle(schedule)
        observed = {index: [] for index in indices}
        for index in schedule:
            checked = trials.sample(policies[index], 'cue_policy_query')
            if checked is None:
                return []
            observed[index].append(checked[1])
        return sorted(indices, key=lambda index: (-mean(observed[index]), index))

    finalists = rank(pool, quota)[:FINALISTS]
    checked = rank(finalists, refine) if finalists else []
    return bank[checked[0]] if checked else ()


def fingerprint(paths, pair):
    """Summarize an unordered role in terms of time and neighboring frequencies."""
    counts, before, after = cue.neighborhoods(paths)
    if not all(counts[word] for word in pair):
        return ()
    terms = [4. * sum(counts[word] for word in pair) / counts.total()]
    for transitions in (before, after):
        neighbors = transitions[pair[0]] + transitions[pair[1]]
        total = neighbors.total()
        if not total:
            return ()
        within = sum(neighbors[word] for word in pair) / total
        frequencies = sorted((count / total for word, count in neighbors.items() if word not in pair), reverse=True)
        terms.extend((within, *(frequencies + [0.] * 4)[:4]))
    return tuple(terms)


def match_role(paths, prior, signature):
    pairs = cue.cue_pairs(paths)
    if prior in pairs:
        return prior, 'same_labels'
    if not signature:
        return (), 'unresolved_role'
    distances = sorted((sum(abs(a - b) for a, b in zip(signature, known, strict=True)), pair)
                       for pair in pairs if (known := fingerprint(paths, pair)))
    if distances and distances[0][0] <= ROLE_LIMIT:
        if len(distances) == 1 or distances[1][0] - distances[0][0] >= ROLE_MARGIN:
            return distances[0][1], 'matched_role'
    return (), 'unresolved_role'


class RepeatOnce:
    """Test a one-step extension of the candidate's own nonreference commands."""

    def __init__(self, policy, commands):
        self.policy, self.commands = policy, commands
        self.fallback, self.guards, self.table = policy.fallback, policy.guards, policy.table
        self.representation = self

    def start(self, observation):
        return self.policy.representation.start(observation), None, False

    def advance(self, state, action, observation):
        history, last, _ = state
        return self.policy.representation.advance(history, action, observation), action, action == last

    def action(self, state, remaining, abort=False):
        history, last, repeated = state
        if not abort and remaining > 1 and last in self.commands and not repeated:
            return last
        return self.policy.action(history, remaining, abort)


def pressure_schedule(capability, seed):
    catalogue = capability.catalogue
    modes = [mode for mode in catalogue.names if mode != catalogue.ordinary]
    schedule = modes * CHALLENGE_REPEATS
    Random(f'{seed}:transient-cue-pressure').shuffle(schedule)
    return schedule


def sequence_probe(trials, actor, mode, commands):
    trace, payout, charge, valid = authenticated_reset(trials.world, trials.reader, actor, mode, trials.floor, trials.score)
    applied = [command for _, command, _ in trace.trace]
    repeated = tuple(sorted({left for left, right in zip(applied[:-1], applied[1:], strict=True)
                             if left == right and left in commands}))
    return mode, repeated, payout, charge, valid


class Renewal:
    """Spend independent pressure resets while preserving the exact operating pairs."""

    def __init__(self, world, seed, extend):
        self.world, self.seed, self.extend = world, seed, extend
        self.capability = world.pressure_capability()
        self.active, self.leases, self.failed = None, 0, False
        self.records = []

    def pair_wrapper(self, pair):
        def collect(native, checked, baseline, candidate, mode, order, score, floor):
            self.active = checked, candidate, score if isinstance(getattr(candidate, 'base', None), cue.Policy) else None
            return pair(native, checked, baseline, candidate, mode, order, score, floor)

        return collect

    def watch_type(self, watch):
        renewal = self

        class Watch:
            def __init__(self, anchor, floor, enabled):
                self.normal = watch(anchor, floor, enabled)
                self.through = renewal.world.spent
                self.number = 0
                self.seed = f'{renewal.seed}:cue-lease:{renewal.leases}'
                renewal.leases += 1

            def alarm(self, candidate, baseline):
                cause = self.normal.alarm(candidate, baseline)
                if cause is not None or renewal.world.spent - self.through < CHALLENGE_PERIOD:
                    return cause
                cause, checked = renewal.probe(self.number, self.seed)
                if checked:
                    self.through = renewal.world.spent
                    self.number += 1
                return cause

        return Watch

    def probe(self, number, seed):
        if self.active is None:
            return None, False
        checked, policy, score = self.active
        if score is None or self.world.spent + checked.interface.horizon + 1 > service.service.TOTAL:
            return None, False
        cap = self.world.pressure_capability()
        if cap != self.capability or cap is None:
            self.failed = True
            return 'mode_mismatch', False
        modes = tuple(dict.fromkeys(pressure_schedule(cap, seed)))
        if not modes:
            return None, False
        commands = frozenset((*policy.base.bindings.values(), policy.base.gap)) - {None, policy.fallback, cap.substitute}
        actor = RepeatOnce(policy, commands) if self.extend else policy
        trials = previous.Trials(self.world, cap, service.service.TOTAL, self.world.baseline, score)
        mode = modes[number % len(modes)]
        start = self.world.spent
        receipt = sequence_probe(trials, actor, mode, commands)
        self.records.append((start, self.world.spent, *receipt))
        _, _, payout, charge, valid = receipt
        if start + charge != self.world.spent or self.world.discovery_scope:
            raise ValueError('a sequence renewal must charge a separate authenticated pressure reset')
        if not valid:
            self.failed = True
            return 'mode_mismatch', True
        return ('sequence_pressure_loss' if payout < trials.floor else None), True


class Learner(ORIGINAL_LEARNER):
    def __init__(self, warm, *, use_censored, reuse, challenge, renewal):
        super().__init__(warm, use_censored=use_censored)
        self.reuse, self.challenge = reuse, challenge
        self.renewal = renewal
        self.cue_archive, self.source_paths = None, ()

    def admitted(self, candidate, proof, ordinary, floor):
        rules = candidate[2]
        if rules[0][0][0] != cue.TAG:
            self.cue_archive = None
            return super().admitted(candidate, proof, ordinary, floor)
        super().admitted(candidate, proof, ordinary, floor)
        pair, commands, _, gap = rules[0][0][2]
        returns = [raw for mode, raw, _, _ in proof['entry_evidence'] if mode == ordinary]
        self.cue_archive = pair, commands, gap, fingerprint(self.source_paths, pair), mean(returns) - floor

    def neutral(self, trials, commands, seed, reference, resets):
        actor = base.DeadlineController(base.exploration.Nonrepeating(commands, reference.fallback, f'{seed}:cue-source'))
        collected = trials.gather(actor, resets, 'cue_roles')
        paths = tuple(previous.words_and_commands(trial)[0] for trial, _ in collected)
        valid = len(collected) == resets and all(type(word) is int for path in paths for word in path)
        self.source_paths = paths if valid else ()
        return valid

    def ready_commands(self, reference, capability):
        commands = tuple(sorted(set(capability.allowed_commands) - {reference.fallback}))
        active = tuple(cmd for cmd in commands if cmd != capability.substitute)
        return commands, active

    def fit_reports(self, trials, reference, capability, seed):
        if self.report.previous is not None:
            return super().fit_reports(trials, reference, capability, seed)
        commands, active = self.ready_commands(reference, capability)
        limit = SOURCE + SEARCH + REFINE + len(pressure_schedule(capability, seed))
        if 2 <= len(active) <= 6 and trials.available() >= limit:
            if self.neutral(trials, commands, seed, reference, SOURCE):
                pairs = cue.cue_pairs(self.source_paths)
                bank = [rules_for(spec) for spec in cue.proposals(pairs, active, True)]
                rules = select(trials, reference, seed, bank, SEARCH, REFINE)
                if rules:
                    return previous.proposal(rules), dict(route=cue.TAG, role='cold', pairs=pairs)
            if not trials.clean:
                return (), dict(route=cue.TAG, role='invalid_source')
        return super().fit_reports(trials, reference, capability, seed)

    def quick_query(self, trials, reference, seed, pair, commands, gap, prior):
        bank = [rules_for((pair, binding, True, gap)) for binding in (commands, commands[::-1])]
        order = list(range(len(bank))) * QUICK_REPEATS
        Random(f'{seed}:cue-rebind-order').shuffle(order)
        actors = [restore(reference, trials.span - 1, rules, evidence=True) for rules in bank]
        returns = [[], []]
        for index in order:
            checked = trials.sample(actors[index], 'archive_rebinding_query')
            if checked is None:
                return ()
            returns[index].append(checked[1])
        selected = max(range(len(bank)), key=lambda i: mean(returns[i]))
        gain = mean(returns[selected]) - trials.floor
        return bank[selected] if prior > 0. and gain >= PRIOR_FRACTION * prior else ()

    def rebind(self, trials, reference, capability, seed):
        prior, binding, gap, signature, gain = self.cue_archive
        commands, active = self.ready_commands(reference, capability)
        if trials.available() < ROLE_CHECK + 2 * QUICK_REPEATS + WARM_SEARCH + WARM_REFINE:
            return (), 'insufficient_role_budget'
        with patch.object(trials.world, 'discovery_scope', True):
            if not self.neutral(trials, commands, seed, reference, ROLE_CHECK):
                return (), 'incomplete_role_source'
            pair, role = match_role(self.source_paths, prior, signature)
            if not pair:
                return (), role
            if all(command in active for command in binding) and (gap is None or gap in active):
                rules = self.quick_query(trials, reference, seed, pair, binding, gap, gain)
                if rules or not trials.clean:
                    return rules, f'{role}_shortlist'
            bank = [rules_for(spec) for spec in cue.proposals((pair,), active, True)]
            return select(trials, reference, seed, bank, WARM_SEARCH, WARM_REFINE), role

    def challenge_policy(self, trials, reference, capability, seed, rules):
        modes = pressure_schedule(capability, seed)
        if not modes or trials.available() < len(modes):
            return 'challenge_budget', ()
        _, bindings, _, gap = rules[0][0][2]
        commands = frozenset((*bindings, gap)) - {None, reference.fallback, capability.substitute}
        policy = restore(reference, trials.span - 1, rules, evidence=True)
        actor = RepeatOnce(policy, commands) if self.challenge else policy
        checks = []
        for mode in modes:
            check = sequence_probe(trials, actor, mode, commands)
            _, _, payout, charge, valid = check
            trials.receipts.append((f'cue_pressure_{mode}', payout, charge, valid))
            checks.append(check)
            if not valid:
                return 'mode_mismatch', tuple(checks)
            if payout < trials.floor:
                return 'sequence_pressure_loss', tuple(checks)
        return 'complete', tuple(checks)

    def fit(self, world, reference, capability, deadline, seed, floor, score):
        start, archived, options, role = world.spent, (), (), None
        if self.renewal.failed:
            return (), 'mode_mismatch', dict(route='invalid_pressure_receipt', source=(), start=start, fit_charge=0)
        status = 'complete'
        if self.reuse and self.cue_archive is not None:
            reserve = len(pressure_schedule(capability, seed)) * (world.interface.horizon + 1)
            trials = previous.Trials(world, capability, deadline - reserve, floor, score)
            rules, role = self.rebind(trials, reference, capability, seed)
            archived = tuple(trials.receipts)
            options = previous.proposal(rules)
            status = 'complete' if trials.clean else 'mode_mismatch'
        if not archived or not options and status == 'complete':
            options, status, proof = super().fit(world, reference, capability, deadline, seed, floor, score)
            details = dict(proof, source=(*archived, *proof['source']))
        else:
            details = dict(route=cue.TAG, source=archived)
        if role is not None:
            details['archive_role'] = role

        if options and options[0][2][0][0][0] == cue.TAG:
            trials = previous.Trials(world, capability, deadline, floor, score)
            nomination = sha256(repr(options[0][2]).encode()).hexdigest()
            status, checks = self.challenge_policy(trials, reference, capability, seed, options[0][2])
            details.update(source=(*details['source'], *trials.receipts), cue_pressure=status, cue_checks=checks,
                           cue_nomination=nomination)
        charge = world.spent - start
        if charge != sum(row[2] for row in details['source']) or world.spent > deadline or world.discovery_scope:
            raise ValueError('cue discovery and pressure tests must account for the entire fit')
        details.update(start=start, fit_charge=charge)
        return options if status == 'complete' else (), status, details


def run(world, reference, seed, floor, score, *, memory, reuse, challenge, use_censored=True):
    if not memory:
        return service.run(world, reference, seed, floor, score, repair=True, use_censored=use_censored)

    renewal = Renewal(world, seed, challenge)
    core = service.service

    def learner(warm, *, use_censored):
        return Learner(warm, use_censored=use_censored, reuse=reuse, challenge=challenge, renewal=renewal)

    with (patch.multiple(previous, Learner=learner, restore=restore),
          patch.multiple(core, authenticated_pair=renewal.pair_wrapper(core.authenticated_pair),
                         LeaseMonitor=renewal.watch_type(core.LeaseMonitor))):
        receipt = service.run(world, reference, seed, floor, score, repair=True, use_censored=use_censored)
    return dict(receipt, sequence_renewals=tuple(renewal.records))
