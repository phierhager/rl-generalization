"""Choose a protected feedback representation using a metered signal check."""

from collections import Counter, defaultdict
from functools import partial
from statistics import mean
from unittest.mock import patch
from weakref import WeakKeyDictionary

from wide_transfer import coherent_context_screen as coherent
from wide_transfer import coherent_local_repair as focused
from wide_transfer import discovery_reset_scope_study as scoped
from wide_transfer import live_coherent_feedback as archive
from wide_transfer import live_transition_credit as transition
from wide_transfer import live_transition_credit_evaluation as evaluation
from wide_transfer import nonrepeating_transition_credit as nonrepeating
from wide_transfer import recurrent_failure_budget_development as service
from wide_transfer import recurrent_failure_budget_receipts as receipts
from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.reset_receipt_development import authenticated_reset
from wide_transfer.transport_learner import CheckedTrials


CONTROL, PRIMARY = 'scoped_transition_control', 'scoped_feedback_portfolio'
ARMS = CONTROL, PRIMARY
SCOUT_RESETS = 12
SCOPE_CHECK_RESETS = 3
MAX_CONTEXTS = focused.INITIAL_SCREEN//coherent.MAX_PLANS
BASE_CONTROL = transition.dispatch
BASE_FAILURE = evaluation.raw_fitting_failure
TRANSITION_FIT_CHARGE = service.FIT_CHARGE


def dispatch(reference, horizon, rules, *, evidence=False):
    if rules and rules[0][0][0] == coherent.TAG:
        return coherent.restore(reference, horizon, rules, evidence=evidence)
    return BASE_CONTROL(reference, horizon, rules, evidence=evidence)


def control(reference, horizon, rules, *, evidence=False):
    with patch.object(transition, 'dispatch', dispatch):
        return transition.control(reference,horizon,rules,evidence=evidence)


def scout(world, reference, capability, deadline, seed, floor, score):
    if not scoped.available_scope(capability.catalogue):
        return None, ()
    cap = world.interface.horizon+1
    if world.spent+cap*SCOUT_RESETS > deadline:
        return 'transition', ()
    allowed = tuple(sorted(set(capability.allowed_commands)-{reference.fallback}))
    if len(allowed) < 2:
        return 'transition', ()
    actor = DeadlineController(nonrepeating.Nonrepeating(allowed, reference.fallback, f'feedback-scout:{seed}'))
    reader = CheckedTrials(EvidenceEpisodes(world, world.read_before_action))
    ledger = []
    ordinary = capability.catalogue.ordinary
    with patch.object(world, 'discovery_scope', True):
        for _ in range(SCOUT_RESETS):
            trial, raw, charge, valid = authenticated_reset(world, reader, actor, ordinary, floor, score)
            if not valid or raw < floor:
                return None, (*ledger,(raw,charge,valid,None,()))
            readings = (trial.observation[0],*(outcome.observation[0] for _,_,outcome in trial.trace[:-1]))
            counts = Counter(readings)
            repeated = tuple(sorted(token for token,n in counts.items() if n>1 and n<len(readings)))
            ledger.append((raw,charge,valid,readings[0],repeated))

    return representation(ledger, floor), tuple(ledger)


def representation(ledger, floor):
    if any(not valid or raw < floor for raw,_,valid,_,_ in ledger):
        return None
    starts = {label for _,_,_,label,_ in ledger}
    recurring = defaultdict(set)
    for _,_,_,label,tokens in ledger:
        for token in tokens:
            recurring[token].add(label)
    sparse = sum(raw>floor for raw,_,_,_,_ in ledger)<=1
    checked = len(ledger)==SCOUT_RESETS and 1 < len(starts) <= MAX_CONTEXTS and any(len(labels)>=2 for labels in recurring.values())
    return 'coherent' if sparse and checked else 'transition'


def check_archive_scope(world, reference, capability, floor, score):
    actor = DeadlineController(coherent.Router(reference, True, ()))
    reader = CheckedTrials(EvidenceEpisodes(world,world.read_before_action))
    ordinary = capability.catalogue.ordinary
    ledger = []
    with patch.object(world, 'discovery_scope', True):
        for _ in range(SCOPE_CHECK_RESETS):
            trial, raw, charge, valid = authenticated_reset(world,reader,actor,ordinary,floor,score)
            ledger.append((trial.observation[0],raw,charge,valid))
            if not valid or raw < floor:
                break
    return tuple(ledger)


class Repair(scoped.Repair):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.representations = WeakKeyDictionary()

    def propose(self, propose, world, reference, capability, deadline, seed, floor, score):
        start = world.spent
        ledger = ()
        if world not in self.representations:
            branch, ledger = scout(world, reference, capability, deadline, seed, floor, score)
            self.representations[world] = branch
        branch = self.representations[world]
        price = world.spent-start
        if price != sum(charge for _,charge,_,_,_ in ledger):
            raise ValueError('each representation check must be charged')
        if branch is None:
            return (), 'mode_mismatch', dict(start=start,global_charge=0,scope_charge=0,fit_charge=price,
                                              feedback_branch=branch,feedback_scout=ledger)
        if branch == 'transition':
            dense_deadline = min(deadline, world.spent+TRANSITION_FIT_CHARGE)
            options, status, evidence = super().propose(propose,world,reference,capability,dense_deadline,seed,floor,score)
            return options,status,dict(evidence,start=start,fit_charge=evidence['fit_charge']+price,
                                       feedback_branch=branch,feedback_scout=ledger)

        evidence = dict(start=start,global_charge=0,scope_charge=0,feedback_branch=branch,feedback_scout=ledger)
        saved = self.archives.get(world)
        if saved is not None and saved.rules[0][0][0]==coherent.TAG and not saved.inspected:
            candidates = archive.transformations(saved.rules,capability.allowed_commands)
            allowance = (world.interface.horizon+1)*(SCOPE_CHECK_RESETS+archive.TRIALS*len(candidates))
            if world.spent+allowance<=deadline:
                saved.inspected = True
                coverage = check_archive_scope(world,reference,capability,floor,score)
                evidence['coherent_scope_check'] = coverage
                if any(not ok or raw<floor for _,raw,_,ok in coverage):
                    return (),'mode_mismatch',dict(evidence,fit_charge=world.spent-start)
                supported = {label for label,_ in saved.rules[0][0][2]}
                if supported.intersection(label for label,_,_,_ in coverage):
                    measured = archive.archive_screen(world,reference,capability,seed,floor,score,candidates)
                    chosen = archive.select(measured,len(candidates),floor,saved.ordinary_gain)
                    valid = all(ok and raw>=floor for _,raw,_,ok in measured)
                    evidence['coherent_repair'] = dict(resets=measured,selected=chosen,anchor=saved.ordinary_gain)
                    if chosen is not None or not valid:
                        options = ((0.,coherent.TAG,candidates[chosen]),) if valid else ()
                        return options,'complete' if valid else 'mode_mismatch',dict(evidence,fit_charge=world.spent-start)
        rules,fit = focused.fit(world,reference,capability,floor,score,seed,deadline,focused.EDIT)
        evidence['coherent_fit'] = {key:value for key,value in fit.items() if key not in ('bank','screened')}
        options = ((0.,coherent.TAG,rules),) if rules else ()
        return options,'complete' if fit['valid'] else 'mode_mismatch',dict(evidence,fit_charge=world.spent-start)


def run(world, reference, seed, floor, score, arm, *, scoped_resets, **kwargs):
    requested = Repair if arm == PRIMARY else scoped.Repair
    fit_charge = archive.FIT_CHARGE if arm == PRIMARY else TRANSITION_FIT_CHARGE
    with (patch.multiple(transition, Repair=requested, dispatch=dispatch),
          patch.object(service, 'FIT_CHARGE', fit_charge)):
        result = transition.run(world,reference,seed,floor,score,transition.TRANSPORT,**kwargs)
    if world.discovery_scope or any(stratum != 0 for stratum in world.discovery_strata):
        raise ValueError('the source reset restriction must remain inside discovery and repair')
    scoped_resets[arm] = len(world.discovery_strata)
    return result


def fit_failure(attempt, floor):
    fitted = attempt['fitted']
    return (BASE_FAILURE(attempt,floor) or archive.raw_fit_failure(fitted,floor)
            or any(not valid or raw<floor for raw,_,valid,_,_ in fitted.get('feedback_scout',()))
            or any(not valid or raw<floor for _,raw,_,valid in fitted.get('coherent_scope_check',())))


def comparison(scoped_resets):
    return patch.multiple(evaluation.window.portfolio, ARMS=ARMS, MARKERS=dict.fromkeys(ARMS), CONTROL=CONTROL,
                          PRIMARY=PRIMARY, run=partial(run,scoped_resets=scoped_resets), control=control)


class Evaluation(evaluation.Evaluation):
    def case(self, family, law, draw):
        counts, tracked = {}, []
        original = evaluation.raw_fitting_failure
        original_verify = transition.verify_attempts

        def record(receipt, capability, floor, cap, seed):
            original_verify(receipt,capability,floor,cap,seed)
            attempts = receipt['attempts']
            branch = attempts[0]['fitted'].get('feedback_branch')
            saved, anchor, inspected = None, None, False
            ordinary = capability.catalogue.ordinary
            for index, attempt in enumerate(attempts):
                fit = attempt['fitted']
                lottery = fit.get('feedback_scout',())
                if index and lottery:
                    raise ValueError('a later fit cannot spend the initial representation check again')
                if lottery and representation(lottery,floor) != branch:
                    raise ValueError('the recorded representation must follow the authenticated scout')
                if fit.get('feedback_branch') != branch:
                    raise ValueError('an adaptation must keep the initially checked representation')
                if any(not 1 <= charge <= cap or not 0. <= raw <= 1. or type(valid) is not bool
                       for raw,charge,valid,_,_ in lottery):
                    raise ValueError('the representation check must verify and charge each neutral reset')
                if branch == 'coherent':
                    self.verify_coherent_attempt(attempt,capability,floor,cap,f'{seed}:{index}',saved,anchor,inspected)
                    inspected |= 'coherent_scope_check' in fit
                if branch == 'transition' or branch is None and not lottery:
                    if sum(fit[key] for key in transition.CHARGES)-sum(item[1] for item in lottery) > TRANSITION_FIT_CHARGE:
                        raise ValueError('the established transition branch must retain its original fitting allowance')
                if attempt['approved']:
                    ordinary_returns = [raw for mode,raw,_,_ in attempt['audit']['entry_evidence'] if mode==ordinary]
                    next_saved = attempt['rules']
                    inspected = inspected and saved==next_saved
                    saved, anchor = next_saved, mean(ordinary_returns)-floor
            tracked.append(branch)

        with (patch.multiple(evaluation, comparison=partial(comparison,counts), raw_fitting_failure=fit_failure),
              patch.object(transition,'verify_attempts',record), patch.object(receipts,'FIT_CHARGE',archive.FIT_CHARGE)):
            row = super().case(family,law,draw)
        if evaluation.raw_fitting_failure is not original:
            raise ValueError('portfolio verification must leave the frozen evaluator untouched')
        if self.families[family].qualified:
            for arm, branch in zip(ARMS,tracked,strict=True):
                row['arms'][arm].update(branch=branch,scoped_resets=counts[arm])
        return row

    @staticmethod
    def verify_coherent_attempt(attempt, capability, floor, cap, seed, saved, anchor, inspected):
        fit = attempt['fitted']
        total = sum(row[1] for row in fit.get('feedback_scout', ()))+fit.get('coherent_fit',{}).get('charge',0)
        checked, supported = False, False
        if 'coherent_scope_check' in fit:
            coverage = fit['coherent_scope_check']
            if (saved is None or inspected or not 0<len(coverage)<=SCOPE_CHECK_RESETS
                    or any(not 1<=charge<=cap or type(ok) is not bool or not 0.<=raw<=1. for _,raw,charge,ok in coverage)):
                raise ValueError('an archive scope check needs one admitted plan and metered resets')
            checked = len(coverage)==SCOPE_CHECK_RESETS and all(ok and raw>=floor for _,raw,_,ok in coverage)
            supported = bool({label for label,_ in saved[0][0][2]}.intersection(label for label,_,_,_ in coverage))
            total += sum(item[2] for item in coverage)
        if 'coherent_repair' in fit:
            repair = fit['coherent_repair']
            if not checked or not supported or repair['anchor'] != anchor:
                raise ValueError('archive reuse must follow one eligible prior admission')
            candidates = archive.transformations(saved,capability.allowed_commands)
            ledger = repair['resets']
            expected = tuple(archive.assignments(len(candidates),seed))
            valid = [type(accepted) is bool and 0. <= raw <= 1. and 1 <= charge <= cap
                     for _,raw,charge,accepted in ledger]
            if not ledger or not all(valid) or tuple(row[0] for row in ledger)!=expected[:len(ledger)]:
                raise ValueError('the coherent archive must follow the authenticated randomized assignments')
            selected = archive.select(ledger,len(candidates),floor,anchor)
            if (repair['selected'] != selected or selected is not None and candidates[selected] != attempt['rules']
                    or any(not ok or raw<floor for _,raw,_,ok in ledger[:-1])):
                raise ValueError('the recertification candidate must reproduce from the current repair trials')
            total += sum(row[2] for row in ledger)
        if total != fit['fit_charge'] or fit_failure(attempt,floor) and attempt['rules'] is not None:
            raise ValueError('a coherent policy needs complete metering and valid source evidence')
