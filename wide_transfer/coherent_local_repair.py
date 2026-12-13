"""Spend a fixed interaction allowance on unresolved starts and local policy edits."""

from collections import Counter, defaultdict
from hashlib import sha256
from itertools import product
from statistics import mean
from unittest.mock import patch

from wide_transfer import coherent_context_screen as screen
from wide_transfer import coherent_plan_completion as completion
from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.reset_receipt_development import authenticated_reset
from wide_transfer.transport_learner import CheckedTrials


FIXED, FOCUSED, EDIT = 'fixed_bank', 'focused_bank', 'focused_edits'
ARMS = FIXED, FOCUSED, EDIT
INITIAL_SCREEN = 64
RELEASE_SIGNAL = .90
REPAIR_ATTEMPTS = 128


def discovery_stage(world, reference, capability, floor, score, seed, deadline):
    recorded, bank = [], []

    def capture(discovery, commands):
        recorded.extend(discovery)
        bank.extend(completion.bank(discovery, commands))
        return tuple(bank)

    with patch.multiple(screen, SCREEN_RESETS=0, plan_bank=capture):
        _, evidence = screen.fit(world, reference, capability, floor, score, seed, deadline)
    return tuple(recorded), tuple(bank), evidence


def pair_votes(discovery):
    votes = Counter()
    for sample in discovery:
        plan = dict(sample.plan)
        for (token, phase), first in sample.plan:
            if phase==0 and (token,1) in plan and first!=plan[token,1]:
                votes[token, tuple(sorted((first,plan[token,1])))]+=1
    return votes


def edits(plan, context, discovery, commands, evidence_pairs):
    actions = dict(plan)
    candidates = []
    direct = Counter((key, action) for row in discovery if row.context==context for key, action in row.plan)
    pooled = Counter((key, action) for row in discovery for key, action in row.plan)
    keys = sorted({key for key,_ in pooled} | set(actions))
    for key, action in product(keys, commands):
        if actions.get(key)==action:
            continue
        token, phase = key
        other = actions.get((token,1-phase))
        pair_support = evidence_pairs[token,tuple(sorted((action,other)))] if other is not None and other!=action else 0
        same_context = direct[key,action]
        if not pair_support and not same_context:
            continue
        changed = actions.copy()
        changed[key] = action
        prior_support = direct[key,actions.get(key)]
        priority = (max(0,same_context-prior_support), pair_support, pooled[key,action], -prior_support)
        candidates.append((priority,tuple(sorted(changed.items()))))
    return sorted(candidates,key=lambda item:(tuple(-value for value in item[0]),item[1]))


class FocusedScreen(screen.Policy):
    def __init__(self, reference, bank, scores, discovery, commands, floor, mutate):
        super().__init__(reference, True)
        self.bank, self.scores, self.floor = bank, scores, floor
        self.mutate, self.discovery, self.commands = mutate, discovery, commands
        self.target = floor+RELEASE_SIGNAL*(1.-floor)
        self.evidence_pairs = pair_votes(discovery)
        self.generated = {}
        self.last = None

    def ranked(self, context):
        local = self.scores[context]
        return sorted(local,key=lambda plan:(-mean(local[plan]),-len(local[plan]),plan))

    def nominate(self, context):
        local = self.scores[context]
        ranked = self.ranked(context)
        if ranked:
            leader = ranked[0]
            if mean(local[leader]) >= self.target:
                return leader if len(local[leader]) < 2 else None
            if self.mutate and mean(local[leader]) > self.floor:
                identity = context, leader
                if identity not in self.generated:
                    self.generated[identity] = edits(leader,context,self.discovery,self.commands,self.evidence_pairs)
                variants = self.generated[identity]
                alternative = next((plan for _,plan in variants if plan not in local), None)
                if alternative is not None:
                    return alternative
        return min(self.bank, key=lambda plan:(len(local.get(plan,())), -mean(local[plan]) if plan in local else 0., plan))

    def plan_for(self, context):
        self.last = self.nominate(context)
        return dict(self.last) if self.last is not None else None


def fit(world, reference, capability, floor, score, seed, deadline, arm):
    cap, start = world.interface.horizon+1, world.spent
    assay_limit = start+cap*(screen.FIT_RESETS+screen.SCREEN_RESETS)
    if assay_limit > deadline:
        return (), dict(valid=True, charge=0, bank=(), routed=0, contexts=0, focus=False, released=0, edits=0, skipped=0)
    discovery, bank, evidence = discovery_stage(world, reference, capability, floor, score, seed, deadline)
    if not bank or not evidence['valid']:
        return (), dict(evidence, bank=bank, routed=0, contexts=0, focus=False, released=0, edits=0, skipped=0)

    reader = CheckedTrials(EvidenceEpisodes(world, world.read_before_action))
    ordinary = capability.catalogue.ordinary
    original = screen.Screen(reference, bank, seed)
    scores, ledger = defaultdict(lambda: defaultdict(list)), []
    commands = tuple(sorted(set(capability.allowed_commands)-{reference.fallback}))
    valid, activated, edited, skipped = True, False, 0, 0
    actor = original
    with patch.object(world, 'discovery_scope', True):
        for index in range(screen.SCREEN_RESETS):
            trial, raw, used, authenticated = authenticated_reset(world, reader, DeadlineController(actor), ordinary, floor, score)
            plan = bank[actor.index] if authenticated else None
            context = trial.observation[0]
            ledger.append((context, plan, raw, used, authenticated))
            if not authenticated or raw < floor:
                valid = False
                break
            scores[context][plan].append(raw)
            if index+1 == INITIAL_SCREEN and arm != FIXED:
                target = floor+RELEASE_SIGNAL*(1.-floor)
                dense_enough = len(bank)*len(scores) <= INITIAL_SCREEN
                if dense_enough and any(mean(values) >= target for results in scores.values() for values in results.values()):
                    activated = True
                    break
        if activated:
            actor = FocusedScreen(reference,bank,scores,discovery,commands,floor,arm==EDIT)
            for _ in range(REPAIR_ATTEMPTS):
                if world.spent+cap > assay_limit:
                    break
                trial, raw, used, authenticated = authenticated_reset(world, reader, DeadlineController(actor), ordinary, floor, score)
                plan = actor.last if authenticated else None
                context = trial.observation[0]
                ledger.append((context,plan,raw,used,authenticated))
                if not authenticated or raw < floor:
                    valid = False
                    break
                if plan is None:
                    skipped += 1
                else:
                    edited += plan not in bank
                    scores[context][plan].append(raw)

    if world.spent-start != evidence['charge']+sum(item[3] for item in ledger):
        raise ValueError('each focused reset and deliberate retreat must be charged')
    routes = {}
    if valid:
        for context, results in sorted(scores.items()):
            passed = [plan for plan,values in results.items() if mean(values)>floor]
            if passed:
                # The tie treatment on the original bank is the frozen screening rule.
                routes[context] = min(passed,key=lambda plan:(-mean(results[plan]),-len(results[plan]),
                                                             bank.index(plan) if plan in bank else len(bank),plan))
    rules = (((screen.TAG, screen.CONTEXT, tuple(routes.items())),()),) if routes else ()
    used_bank = {context:tuple(results) for context,results in scores.items()}
    return rules, dict(valid=valid, charge=world.spent-start, bank=bank, screened=used_bank,
                       routed=len(routes), contexts=len(scores), focus=activated, edits=edited,
                       skipped=skipped, screen_resets=len(ledger), positive=evidence['positive'],
                       discovery_sha256=evidence['ledger_sha256'],
                       ledger_sha256=sha256(repr(ledger).encode()).hexdigest())
