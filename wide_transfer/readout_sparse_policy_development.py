"""Test source coverage and policy-level search in disclosed sparse-return tasks."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean
from unittest.mock import patch

from confirmatory.study import write_json
from wide_transfer import acquired_readout_roles as roles
from wide_transfer import compact_readout_development as compact
from wide_transfer import readout_decision_selection as comparison
from wide_transfer import readout_history_proposals as history
from wide_transfer import readout_response_window as window
from wide_transfer import readout_response_window_external_panel as panel
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.recurrent_failure_budget_development import FIT_CHARGE
from wide_transfer.reset_receipt_development import authenticated_reset


TAG = 'binary_reply_policy'
ARMS = 'repeated_queries', 'spread_queries', 'spread_and_search'
DRAWS = tuple(range(1976000, 1976008))
LAWS = 'stationary', 'dynamics', 'objective'
ORIGINAL_VALIDATE, ORIGINAL_RESTORE = history.validate_producers, comparison.restore


class SourceSurvey(roles.ReadoutPolicy):
    def start(self, observation):
        return super().start(observation), frozenset()

    def advance(self, state, action, observation):
        context, seen = state
        current = super().advance(context, action, observation)
        _, cue, _, ages = current
        candidates = [role.cue for age, role in zip(ages,self.roles,strict=True)
                      if age in role.delays and cue in role.tokens and cue not in self.passive]
        if len(candidates)==1:
            seen = seen.union(candidates)
        return current, seen

    def action(self, state, remaining, abort=False):
        context, seen = state
        reference, cue, _, _ = context
        if not abort and cue in seen:
            return self.reference.action(reference, remaining)
        return super().action(context, remaining, abort)


class SpreadReplies(window.SingleReply):
    def action(self, state, remaining, abort=False):
        context, _ = state
        (reference, cue, _, _), readings, _, _ = context
        if not abort and cue in self.owner and readings[self.owner[cue]] and not all(readings):
            return self.reference.action(reference, remaining)
        return super().action(state, remaining, abort)


def validate_producers(*args):
    with patch.object(roles, 'ReadoutPolicy', SourceSurvey):
        return ORIGINAL_VALIDATE(*args)


def restore(reference, horizon, rules, *, evidence=False):
    if rules[0][0][0] != TAG:
        return ORIGINAL_RESTORE(reference, horizon, rules, evidence=evidence)
    (tag, _, codes, passive, cues, commands, mask, alternate), _ = rules[0]
    if tag != TAG or len(cues)!=2 or len(codes)!=2 or len(commands)!=2:
        raise ValueError('binary policy search requires two identified sources, cues, and commitment commands')
    readouts = tuple(roles.Role(*code) for code in codes)

    def choose(cue, readings):
        if not all(readings):
            return None
        bits = [int(sum(item.token==role.tokens[1] for item in replies)*2>=len(replies))
                for role,replies in zip(readouts,readings,strict=True)]
        bit = ((mask >> (2*bits[0]+bits[1])) & 1) ^ int(alternate and cue==cues[1])
        return commands[bit]

    return DeadlineController(SpreadReplies(reference, readouts, passive, (), choose, cues, evidence=evidence))


def find_policy(world, reference, seed, score, survey_resets=24):
    passive = ()

    def discover(traces, tokens, commands, minimum_effect):
        nonlocal passive
        passive = tuple(sorted(tokens))
        return window.window_roles(traces, tokens, commands, minimum_effect)

    with (patch.multiple(compact, shared_roles=discover, SHARED=survey_resets), patch.object(roles, 'FIT_RESETS', 0)):
        _, evidence = compact.propose(world, reference, seed, resegment=True, method='scoped', score=score)
    found, cues = evidence.get('roles', ()), evidence.get('cues', ())
    cap = world.pressure_capability()
    unavailable = {cap.substitute, reference.fallback, *(role.command for role in found)}
    commands = tuple(sorted(set(cap.allowed_commands)-unavailable))
    if (evidence['status']!='complete' or len(found)!=2 or any(len(role.tokens)!=2 for role in found)
            or len(commands)!=2 or len(cues)!=2):
        return (), evidence, ()
    codes = tuple((role.cue,role.command,role.delays,role.tokens) for role in found)
    candidates = [(mask, alternate) for mask in range(16) for alternate in (False,True)]
    Random(f'precommitted-binary-bank:{seed}').shuffle(candidates)
    floor, reader = world.baseline, comparison.checked_trials(world)
    results, positive = [], {}

    def sample(mask, alternate):
        rule = (((TAG,'binary_bank',codes,passive,tuple(sorted(cues)),commands,mask,alternate),()),)
        actor = restore(reference, world.interface.horizon, rule, evidence=True)
        _, raw, charge, verified = authenticated_reset(world,reader,actor,cap.catalogue.ordinary,floor,score)
        results.append((mask,alternate,raw,charge,verified))
        return rule, raw, verified and raw>=floor

    cap_charge = world.interface.horizon+1
    if world.spent+len(candidates)*cap_charge>FIT_CHARGE:
        return (), evidence, ()
    for candidate in candidates:
        rule, raw, valid = sample(*candidate)
        if not valid:
            return (), evidence, tuple(results)
        if raw > floor:
            positive[candidate] = rule, [raw]
    for _ in range(3):
        if world.spent+len(positive)*cap_charge>FIT_CHARGE:
            break
        for candidate, (_, values) in positive.items():
            _, raw, valid = sample(*candidate)
            if not valid:
                return (), evidence, tuple(results)
            values.append(raw)
    selected = max(positive.values(),key=lambda entry:mean(entry[1]),default=((),()))
    return selected[0], evidence, tuple(results)


def case(identity, arms_to_compare=ARMS):
    family, law, draw = identity
    seed = f'disclosed-sparse-policy-search:v1:{family}:{draw}'
    arms = {}
    for arm in arms_to_compare:
        spread = arm!='repeated_queries'
        use_bank = arm in ('spread_and_search','longer_survey_and_search')
        world = panel.Episodes(family, law, 0, f'{seed}:fit')
        try:
            reference = panel.reference(world)
            with (patch.object(comparison,'pooled_roles',window.window_roles),
                  patch.object(compact,'RequestReadout',SpreadReplies if spread else window.SingleReply),
                  patch.object(history,'validate_producers',validate_producers if spread else ORIGINAL_VALIDATE),
                  patch.object(comparison,'restore',restore)):
                if use_bank:
                    survey = 40 if arm=='longer_survey_and_search' else compact.SHARED
                    chosen, evidence, screen = find_policy(world,reference,seed,lambda _:world.raw,survey)
                else:
                    rows = []
                    bank,predicted,evidence = comparison.fit_bank(world,reference,seed,lambda _:world.raw,
                                                                  lambda *trial:rows.append(trial))
                    chosen,screen = bank[predicted] if bank else (),()
                result = comparison.admit_and_assess(panel,family,law,seed,chosen,world.spent)
                result.update(sources=len(evidence.get('roles',())), source_status=evidence['status'],
                              omitted=evidence.get('omission'), collected=evidence.get('active'),
                              policy_screen=screen)
                if not use_bank:
                    offset=compact.REF+compact.SHARED+roles.ABLATION_RESETS*(result['sources']+1)
                    fit=rows[offset:offset+comparison.predictive.RETURN_TRIALS] if evidence['status']=='complete' else ()
                    result['positive_fit']=sum(raw>world.baseline for raw,_,_ in fit)
                arms[arm]=result
        finally:
            world.close()
    return dict(family=family,law=law,draw=draw,arms=arms)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=4) as pool:
        write_json(args.output,list(pool.map(case,product((panel.CUSTODY,panel.ESCROW),LAWS,DRAWS))))
