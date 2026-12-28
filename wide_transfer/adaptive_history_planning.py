"""Use conserved event roles or measured transitions where the evidence supports them."""

from contextlib import contextmanager
from functools import partial
from hashlib import sha256
import json
from unittest.mock import patch
from weakref import WeakSet

from wide_transfer import live_pending_event_study as ordered
from wide_transfer import pending_event_roles as roles
from wide_transfer import scoped_composed_feedback as composed
from wide_transfer import sequential_readout_entry as admission
from wide_transfer import terminal_evidence_planning as graph
from wide_transfer.envelope_learner import DeadlineController


base = composed.base
ROLE_MODE = 'scoped_pending_events'
GRAPH_MODE = 'terminal_transition_backup'
PLANNED_PRESSURE_REPEATS = 16


class RoutedEvents:
    guards, table = {}, {}

    def __init__(self, reference, programmes, evidence):
        self.reference, self.representation = reference,self
        self.fallback, self.evidence = reference.fallback,evidence
        self.programmes = dict(programmes)

    def start(self, observation):
        token = observation[0] if self.evidence else observation
        program = self.programmes.get(token)
        if program is None:
            return None,None
        actor = roles.Policy(self.reference,program,self.evidence)
        return actor,actor.start(observation)

    def advance(self, state, action, observation):
        actor,context = state
        return (actor,actor.advance(context,action,observation)) if actor else state

    def action(self, state, remaining, abort=False):
        actor,context = state
        return actor.action(context,remaining,abort) if actor else self.fallback


def restore(reference, horizon, rules, *, evidence=False):
    _, mode, routes = rules[0][0]
    if mode==ROLE_MODE:
        return DeadlineController(RoutedEvents(reference,routes,evidence))
    return composed.restore(reference,horizon,rules,evidence=evidence)


def transformations(rules, commands):
    (tag,mode,routes),_ = rules[0]
    if mode!=ROLE_MODE:
        return composed.transformations(rules,commands)
    labels = tuple(label for label,_ in routes)
    program = routes[0][1]
    if any(candidate!=program for _,candidate in routes):
        raise ValueError('one ordered interpretation must apply to the checked start contexts')
    variants = ordered.transformations((((ordered.pending.TAG,mode,program),()),),commands)
    return tuple((((tag,mode,tuple((label,variant[0][0][2]) for label in labels)),()),)
                 for variant in variants)


def role_eligibility(histories):
    """Require a single request cue and several issue cues competing in the inventory."""
    for issues, requests in roles.roles(histories):
        if len(issues)<2 or len(requests)!=1:
            continue
        observed_order = False
        for trajectory in histories:
            pending = set()
            for token in trajectory:
                if token in issues:
                    pending.add(token)
                    observed_order |= len(pending)>1
                elif token in requests:
                    pending.clear()
        if observed_order:
            return True
    return False


def graph_build(build, arm, model, world, reference, capability, deadline, seed, floor, score):
    logger = base.transition.credit
    checked = logger.authenticated_reset
    evidence = []

    def capture(*args, **kwargs):
        trial,raw,charge,ok = checked(*args,**kwargs)
        if ok and raw>=floor:
            tokens = (trial.observation[0],*(outcome.observation[0] for _,_,outcome in trial.trace))
            commands = tuple(command for _,command,_ in trial.trace)
            evidence.append((tokens,commands,raw-floor))
        return trial,raw,charge,ok

    with patch.object(logger,'authenticated_reset',capture):
        proposals,status,fitting = build(arm,model,world,reference,capability,deadline,seed,floor,score)
    transition = fitting.get('transition_fit',{})
    if (proposals or status!='complete' or len(evidence)!=logger.RESETS
            or transition.get('status')!='state_count' or transition.get('states',0)<=logger.MAX_STATES
            or not any(gain>0 for _,_,gain in evidence)):
        return proposals,status,fitting
    fingerprint = sha256(json.dumps(evidence,separators=(',',':'),allow_nan=False).encode()).hexdigest()
    if fingerprint!=transition['fingerprint']:
        raise ValueError('a planning proposal must reuse the exact authenticated transition log')
    scaled = [(tokens,commands,gain/(1.-floor)) for tokens,commands,gain in evidence]
    edges,reward = graph.fit(scaled,reference.fallback)
    table = graph.plan(edges,reward,12)
    if table:
        labels, commands = zip(*table,strict=True)
        rules = (((logger.TAG,GRAPH_MODE,labels,(commands,)),()),)
        proposals = ((0.,logger.TAG,rules),)
        fitting = dict(fitting,terminal_plan=dict(log=fingerprint,support=len(labels),horizon=12))
    return proposals,status,fitting


@contextmanager
def configured():
    eligible = WeakSet()
    scout = base.scout
    run = base.run
    build = base.transition.build
    admit, verify_admission = admission.short_admission,admission.verify_admission

    def checked_scout(world, reference, capability, deadline, seed, floor, score):
        reset = base.authenticated_reset
        histories = []

        def capture(*args, **kwargs):
            trial,raw,charge,ok = reset(*args,**kwargs)
            if ok and raw>=floor:
                histories.append((trial.observation[0],*(outcome.observation[0] for _,_,outcome in trial.trace[:-1])))
            return trial,raw,charge,ok

        with patch.object(base,'authenticated_reset',capture):
            branch, receipts = scout(world,reference,capability,deadline,seed,floor,score)
        if branch=='coherent' and len(histories)==base.SCOUT_RESETS and role_eligibility(histories):
            eligible.add(world)
        return branch,receipts

    def fit(world, reference, capability, floor, score, seed, deadline, arm):
        if world not in eligible:
            return composed.fit(world,reference,capability,floor,score,seed,deadline,arm)
        reset = ordered.authenticated_reset
        initial = []

        def capture(*args, **kwargs):
            trial,raw,charge,ok = reset(*args,**kwargs)
            if ok and raw>=floor and len(initial)<ordered.pending.SCOUTS:
                initial.append(trial.observation[0])
            return trial,raw,charge,ok

        with patch.object(ordered,'authenticated_reset',capture):
            rules,evidence = ordered.fit(world,reference,capability,floor,score,seed,deadline,arm)
        if rules:
            program = rules[0][0][2]
            routes = tuple((label,program) for label in sorted(set(initial)))
            rules = (((base.coherent.TAG,ROLE_MODE,routes),()),)
        return rules,dict(evidence,ordered_events=True)

    def checked_run(world, reference, seed, floor, score, arm, **kwargs):
        if arm!=base.PRIMARY:
            return run(world,reference,seed,floor,score,arm,**kwargs)
        with patch.object(base.transition,'build',partial(graph_build,build)):
            return run(world,reference,seed,floor,score,arm,**kwargs)

    def checked_admit(native, checked, reference, capability, proposal, floor, score, seed,
                      minimum=None, *, reset):
        header = proposal[2][0][0]
        if header[:2]!=(base.transition.credit.TAG,GRAPH_MODE):
            return admit(native,checked,reference,capability,proposal,floor,score,seed,minimum,reset=reset)
        with patch.object(admission.admission,'RESET_REPEATS',PLANNED_PRESSURE_REPEATS):
            result,receipt = admit(native,checked,reference,capability,proposal,floor,score,seed,minimum,reset=reset)
        return result,dict(receipt,planned_pressure_repeats=PLANNED_PRESSURE_REPEATS)

    def checked_verification(receipt, capability, floor, cap, seed):
        repeats = receipt.get('planned_pressure_repeats')
        if repeats is None:
            return verify_admission(receipt,capability,floor,cap,seed)
        if repeats!=PLANNED_PRESSURE_REPEATS:
            raise ValueError('a planned policy needs the sealed repeated pressure schedule')
        with patch.object(admission.admission,'RESET_REPEATS',repeats):
            return verify_admission(receipt,capability,floor,cap,seed)

    with (composed.configured(), patch.multiple(base,scout=checked_scout,run=checked_run),
          patch.multiple(admission,short_admission=checked_admit,verify_admission=checked_verification),
          patch.object(base.focused,'fit',fit), patch.object(base.coherent,'restore',restore),
          patch.object(base.archive,'transformations',transformations)):
        yield
