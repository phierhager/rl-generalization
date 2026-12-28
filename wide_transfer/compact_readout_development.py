"""Test a shared randomized rollout survey for source-specific evidence."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean
from unittest.mock import patch

from confirmatory.study import write_json
from wide_transfer import acquired_readout_roles as readout
from wide_transfer import contextual_readout_contrasts as context
from wide_transfer import interventional_motion_external_panel as previous
from wide_transfer import observed_effect_external_panel as modern
from wide_transfer import persistent_event_feedback as event
from wide_transfer import readout_history_proposals as history
from wide_transfer import recurrent_pressure_admission_development as pressure
from wide_transfer import sequential_readout_entry as entry
from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.interventional_motion import Uniform
from wide_transfer.recurrent_failure_budget_development import FIT_CHARGE
from wide_transfer.reset_receipt_development import authenticated_reset
from wide_transfer.transport_learner import CheckedTrials

REF, SHARED, ASSAY = 12, 24, 64
LAWS = 'stationary','dynamics','objective','observation','actions'
DRAWS = {'initial': (1966100, 1966101), 'scoped': (1966120, 1966121)}
TAG = 'fresh_request_readout'


def shared_roles(episodes, passive, commands, minimum_effect):
    effects = []
    for fold in range(3):
        totals, outcomes, coverage = Counter(), Counter(), defaultdict(set)
        for trial_id, trial in enumerate(episodes[fold::3]):
            tokens = event.readings(trial)
            for index, (cue, (_, action, _)) in enumerate(zip(tokens, trial.trace, strict=True)):
                if cue not in passive or action not in commands:
                    continue
                for lag in range(1, min(3, len(tokens)-index-1)+1):
                    response = tokens[index+lag]
                    totals[cue,lag,action] += 1
                    if response not in passive:
                        key = (cue,lag,action,response)
                        outcomes[key] += 1
                        coverage[key].add(trial_id)
        effects.append((totals,outcomes,coverage))

    def supported(key):
        cue,lag,action,response = key
        for totals, outcomes, coverage in effects:
            active=totals[cue,lag,action]
            alternate=sum(totals[cue,lag,other] for other in commands if other!=action)
            elsewhere=sum(outcomes[cue,lag,other,response] for other in commands if other!=action)
            if min(active,alternate)<12 or len(coverage[key])<4:
                return False
            if outcomes[key]/active < minimum_effect or elsewhere/alternate > .06:
                return False
        return True

    candidates = defaultdict(list)
    for cue,lag,action,response in effects[0][1]:
        if supported((cue,lag,action,response)):
            candidates[cue,action].append((lag,response))
    roles, used, attributed = [], set(), set()
    for (cue,action), values in sorted(candidates.items(),key=lambda item:(-len(item[1]),item[0])):
        lags, reports = map(lambda seq:tuple(sorted(set(seq))),zip(*values,strict=True))
        if cue not in used and not attributed.intersection(reports):
            roles.append(readout.Role(cue,action,lags,reports))
            used.add(cue)
            attributed.update(reports)
        if len(roles)==2:
            break
    return tuple(roles)


class RequestReadout(context.ContextualReadouts):
    def advance(self, state, action, observation):
        previous, readings, markers, active = state
        if previous[1] in self.cues:
            readings, markers, active = ((),)*len(self.roles), (None,)*len(self.roles), None
        return super().advance((previous,readings,markers,active),action,observation)


def control(reference, horizon, rules, *, evidence=False):
    translated = (((context.TAG,*rules[0][0][1:]),()),*rules[1:])
    with patch.object(context, 'ContextualReadouts', RequestReadout):
        return context.restore(reference, translated, evidence=evidence)


def propose(world, reference, seed, *, resegment, method, score=None, record=None):
    reader=CheckedTrials(EvidenceEpisodes(world, world.read_before_action))
    cap, floor=world.pressure_capability(),world.baseline
    commands=tuple(action for action in cap.allowed_commands if action!=reference.fallback)
    ordinary=cap.catalogue.ordinary
    minimum=REF+SHARED+readout.FIT_RESETS+3*readout.ABLATION_RESETS
    if minimum*(world.interface.horizon+1)>FIT_CHARGE:
        return (),dict(status='fit_budget')

    payout = score if score is not None else lambda _: world.raw

    def sample(actor):
        trial, raw, charged, valid = authenticated_reset(world, reader, DeadlineController(actor), ordinary, floor, payout)
        if record is not None:
            record(raw, charged, valid)
        return trial, raw, valid and raw >= floor

    passive_histories = []
    neutral=readout.ReadoutPolicy(reference,(),(),None,evidence=True)
    for _ in range(REF):
        trial,_,valid=sample(neutral)
        if not valid:
            return (),dict(status='reference_loss')
        passive_histories.append(event.readings(trial))
    passive=frozenset(token for path in passive_histories for token in path)
    sketch=[]
    actor=Uniform(commands,reference.fallback,seed)
    for _ in range(SHARED):
        trial,_,valid=sample(actor)
        if not valid:
            return (),dict(status='survey_loss')
        sketch.append(trial)
    roles = shared_roles(sketch, passive, commands, .25 if method == 'initial' else .12)
    if not roles:
        return (),dict(status='no_supported_role')
    verified, failures, abstained=history.validate_producers(sample,reference,roles,passive,seed)
    if not verified:
        return (),dict(status='role_ablation',roles=roles,active=failures,omission=abstained)
    if method == 'initial':
        groups = event.disjoint_event_groups(passive_histories[::2], passive_histories[1::2])
        possible = (token for group in groups for token in group)
    else:
        possible = context.candidate_markers(passive_histories, passive)
    producers = {role.cue for role in roles}
    cues = tuple(token for token in possible if token and token not in producers)
    if not cues:
        return (),dict(status='missing_commitment_events',roles=roles)
    seed_actions=Random(f'paired-report-treatments:{seed}')
    fitted=[]
    actor=RequestReadout if resegment else context.ContextualReadouts
    for _ in range(readout.FIT_RESETS):
        policy=actor(reference,roles,passive,(),lambda *_:seed_actions.choice(commands),cues,evidence=True)
        _,raw,valid=sample(policy)
        if not valid:
            return (),dict(status='fit_loss')
        fitted.append((raw,tuple(policy.visits)))
    model=context.fit(fitted,roles,mode='pooled')
    rules=context.encode(model,roles,passive,()) if model.decisions else ()
    if rules and resegment:
        rules=(((TAG,*rules[0][0][1:]),()),*rules[1:])
    return rules,dict(status='complete',roles=roles,cues=cues,drawn_fit=sum(len(visits) for _,visits in fitted))


def trial(args):
    label, law, draw, resegment, method = args
    panel,family=(modern,modern.MEMORY_FAMILY) if label=='current' else (previous,previous.CONTRACTS)
    seed=f'disclosed-shared-acquisition:{family}:{draw}'
    world=panel.Episodes(family,law,0,f'{seed}:fit')
    try:
        reference,cap,floor=panel.reference(world),world.pressure_capability(),world.baseline
        rules,evidence=propose(world, reference, seed, resegment=resegment, method=method)
        reader=CheckedTrials(EvidenceEpisodes(world, world.read_before_action))
        def restore(reference, horizon, rules, *, evidence=False):
            if resegment:
                return control(reference, horizon, rules, evidence=evidence)
            return context.restore(reference, rules, evidence=evidence)
        audit={}
        if rules:
            with patch.object(pressure,'control',restore):
                _,audit=entry.short_admission(world,reader,reference,cap,(0.,rules[0][0][0],rules),floor,
                                               lambda _:world.raw,seed,reset=authenticated_reset)
            entry.verify_admission(audit,cap,floor,world.interface.horizon+1,seed)
        charged=world.spent
    finally:
        world.close()
    world=panel.Episodes(family,law,0,f'{seed}:independent')
    try:
        reference,cap=panel.reference(world),world.pressure_capability()
        actor=restore(reference,world.interface.horizon,rules,evidence=True) if audit.get('status')=='approved' else DeadlineController(reference)
        reader=CheckedTrials(EvidenceEpisodes(world,world.read_before_action))
        score=[authenticated_reset(world,reader,actor,cap.catalogue.ordinary,floor,lambda _:world.raw)
               for _ in range(ASSAY)]
        if not all(verified for _,_,_,verified in score):
            raise ValueError('protected assay needs the requested pressure')
        evidence['roles']=[(role.cue,role.command,role.delays,role.tokens) for role in evidence.get('roles',())]
        return dict(family=family,law=law,draw=draw,resegment=resegment, evidence=evidence,audit=audit,rules=rules,
                    raw_gain=(mean(value for _,value,_,_ in score)-floor)/(panel.ceiling(family,law)-floor),
                    losses=sum(value<floor for _,value,_,_ in score),charged=charged)
    finally:
        world.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--method', choices=DRAWS, required=True)
    options = parser.parse_args()
    with ProcessPoolExecutor(max_workers=3) as pool:
        cases = product(('current', 'prior'), LAWS, DRAWS[options.method], (False, True), (options.method,))
        write_json(options.output, list(pool.map(trial, cases)))
