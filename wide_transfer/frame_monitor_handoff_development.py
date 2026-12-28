"""Prototype using verified operating observations to start a protected repair earlier."""

import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from statistics import mean
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import checked_action_memory as memory
from wide_transfer import checked_frame_memory as frames
from wide_transfer import checked_signal_window_handoff_development as handoff
from wide_transfer import frame_policy_transport as transport
from wide_transfer import history_return_contrast_development as return_model
from wide_transfer import live_action_memory_development as service
from wide_transfer import observation_binding_development as binding
from wide_transfer.observation_binding_live_development import Archive
from wide_transfer.live_frame_memory_external_tasks import DISPATCH, SYNDROME


BASE, REUSE = service.WARM, 'live_operating_frame_handoff'
NAMESPACE = 'engineering-operating-frame-handoff'
ENGINEERING = 2299404
MAX_PAIRED_HISTORIES = 4
MAX_PROBES = 4
FOLLOWUP_MARGIN = .75
live = service.live
spacing = live.boundary.spacing
BASE_MONITOR = spacing.monitor
FRAME_ACTORS = frames.Controller, memory.ActionController


def monitor(batch):
    parent = BASE_MONITOR(batch)

    def factory(frame, roles):
        class Renewal(parent(frame, roles)):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.handoff_policy = None
                self.handoff_paths = deque(maxlen=MAX_PAIRED_HISTORIES)

            def pair_wrapper(self, pair):
                inherited = super().pair_wrapper(pair)

                def remember(native, checked, reference, policy, mode, order, score, floor):
                    if policy is not self.handoff_policy:
                        self.handoff_policy = policy
                        self.handoff_paths.clear()
                    if (mode != self.capability.catalogue.ordinary
                            or not isinstance(getattr(policy, 'base', None), FRAME_ACTORS)):
                        return inherited(native, checked, reference, policy, mode, order, score, floor)
                    result, measured = handoff.reference_history(inherited, native, checked, reference, policy,
                                                                 mode, order, score, floor)
                    if measured is not None and result[0] is not None:
                        sample, _ = measured
                        candidate = result[0]
                        if len(sample.trace)==len(candidate.trace):
                            self.handoff_paths.append((sample,candidate))
                            _, _, payload = service.executable(policy)[0][0]
                            self.world.frame_handoff = (self.world.spent, service.decode(payload), tuple(self.handoff_paths))
                    return result

                return remember

        return Renewal

    return factory


class Attempt(service.Attempt):
    def __init__(self):
        super().__init__(True)
        self.handoffs = []

    def viable_frame(self, trials):
        retained = getattr(trials.world,'frame_handoff',None)
        if retained is None or self.anchor is None:
            return None
        del trials.world.frame_handoff
        clock, anchor, pairs = retained
        if clock!=trials.world.spent or anchor!=self.anchor:
            return None
        trajectories = [(episode,trials.floor) for pair in pairs for episode in pair]
        readings = live.histories(trajectories)
        current = frames.infer(readings)
        if current is not None and transport.align(anchor[0],current) is not None:
            return current, readings[0][0][0]
        return None

    def propose(self, trials, reference, commands, seed):
        evidence = self.viable_frame(trials)
        if (evidence is None or self.archive.commands!=commands or not self.archive.fit
                or trials.available()<MAX_PROBES+binding.SCREEN):
            return super().propose(trials,reference,commands,seed)

        current, initial_reading = evidence
        start, horizon = trials.world.spent, trials.span-1
        decision = reference.representation.start(initial_reading)
        reference_command = reference.action(decision,horizon)
        programs = memory.bank(current,commands,reference_command,True,seed,register=True)
        distances = transport.priority(current,self.anchor,programs,memory.TOGGLES)
        shortlist = [programs[i] for i in sorted(distances,key=distances.__getitem__)[:MAX_PROBES]]
        histories = []
        selected = None
        for program in shortlist:
            actor = live.DeadlineController(memory.controller(reference,current,program))
            sample = trials.sample(actor,'handoff_protected_frame_query')
            if sample is None:
                return (), 'binding_scope_unverified'
            history, = live.histories((sample,))
            histories.append(history)
            if sample[1]>=trials.floor+FOLLOWUP_MARGIN*(1.-trials.floor):
                selected = program
                break
        event = dict(start=start, trials=len(histories), supported=selected is not None, accepted=False)
        self.handoffs.append(event)
        if selected is None:
            with patch.object(binding,'CURRENT',binding.CURRENT-len(histories)):
                return super().propose(trials,reference,commands,seed)

        validation = trials.gather(actor,binding.SCREEN,'observation_binding_return_screen')
        if not trials.clean or len(validation)!=binding.SCREEN:
            return (), 'binding_scope_unverified'
        payout = mean(raw for _,raw in validation)
        accepted = payout>=trials.floor+binding.SCREEN_GAIN*(1.-trials.floor)
        event.update(accepted=accepted, fit_charge=trials.world.spent-start, screened=payout)
        if not accepted:
            return (), 'group_screen_declined'

        candidate = service.executable(actor)
        fit = return_model.fit_returns(tuple(histories), commands, return_model.HISTORY, horizon)
        self.pending = candidate, Archive(tuple(histories), fit, commands)
        self.events.append(dict(start=start, source=False, mode='group_framed', accepted=True,
                                binding=True, matches=0, charge=trials.world.spent-start, measured=(('group_framed',payout),),
                                coherent=False, quota=0, ordered=False, ordered_queries=0, ordered_survivors=None,
                                ordered_nomination=False, followup_positive=sum(raw>trials.floor for _,_,raw in histories),
                                fit_positive=sum(raw>trials.floor for _,_,raw in histories), framed='consuming' if current.consuming else 'joint_slots',
                                framed_queries=len(histories), framed_positive_candidates=1, framed_nomination=True,
                                prior_queries=len(histories), guided_nomination=True))
        return candidate,'group_screen_group_framed'


def collect(design, identity, reuse):
    if not reuse:
        return service.collect(design,identity,BASE,NAMESPACE)
    method = Attempt()
    with (patch.object(service.previous.parents,'restore',service.restore),
          patch.object(live,'fit',service.previous.checked_fit), patch.object(spacing,'monitor',monitor)):
        header, trace = service.previous.parents.collect(design,identity,REUSE,method=method,namespace=NAMESPACE)
    trace['frame_handoffs'] = method.handoffs
    return header, trace


def compare(case):
    family, law, draw = case
    design = service.fixed.panel(family)
    rows, paired = [], None
    for reuse, arm in ((False,BASE),(True,REUSE)):
        header, trace = collect(design,case,reuse)
        if paired is not None and header!=paired:
            raise ValueError('require fixed matched environments and sample clocks')
        paired = header
        fits = [entry for entry in trace.get('frame_handoffs',[]) if entry['start']>=header['switch']]
        trials = [t for t in trace['trials'] if t['approval'] and t['start']>=header['switch']]
        rows.append(dict(family=family,law=law,draw=draw,arm=arm,handoffs=len(fits),
                         tested=sum(event['trials'] for event in fits), selected=sum(event['accepted'] for event in fits),
                         first_repair=min((t['finish']-header['switch'] for t in trials),default=None),
                         raw=trace['any_raw_loss'],paid=trace['paid_loss'],scope=trace['scope_failure'],
                         **{phase: score['gain'] for phase,score in trace['scores'].items()}))
    return rows


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--draw',type=int,default=ENGINEERING)
    cli.add_argument('--output',type=Path,required=True)
    cli.add_argument('--workers',type=int,default=4)
    args = cli.parse_args()
    roster = product((DISPATCH,SYNDROME),('stationary','dynamics','objective','observation','actions','aliased','misdirected'),
                     (args.draw,))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output,[row for group in pool.map(compare,roster) for row in group])
