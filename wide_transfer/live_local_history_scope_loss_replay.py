"""Locate the first hidden commitment in an authenticated operating loss."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import write_json
from wide_transfer import first_harm_commitment_replay as audit
from wide_transfer import live_local_history_scope_study as design


def replay(identity, signed, serialized, *, learner=design.learner, panel=design.panel,
           evaluate=design.evaluate_case, commitment_details=None):
    choose, collect = learner.Candidate.action, learner.collect
    world, arm = None, None
    losses = []

    class Observed(panel.Episodes):
        def reset(self):
            nonlocal world
            reading = super().reset()
            world = self
            self.episode_clock = self.spent
            self.pending_scope_action = None
            self.unfamiliar_clock = None
            self.commitment = None
            return reading

        def step(self, command):
            scope_action = self.pending_scope_action
            self.pending_scope_action = None
            if self.switch != signed['switch'] or self.requested != self.menu.ordinary:
                return super().step(command)

            prior_failure, age, previous = self.task.failure, self.task.age, self.task.last
            executed, result = super().step(command)
            if prior_failure is None and self.task.failure is not None:
                self.commitment = dict(commit_clock=self.spent, episode_age=age, previous_command=previous,
                                       command=executed, scope_action=scope_action,
                                       last_unfamiliar_clock=self.unfamiliar_clock, pressure_stratum=self.delivered[1])
                if commitment_details is not None:
                    self.commitment.update(commitment_details(self.task, age))
            if (scope_action and scope_action['command'] == command
                    and not scope_action['abort'] and not scope_action['supported']):
                self.unfamiliar_clock = self.spent

            if result.done and self.raw < self.baseline:
                if self.commitment is None:
                    raise ValueError('an authenticated operating loss requires a recorded commitment')
                losses.append(dict(arm=arm, alarm=self.spent, episode_clock=self.episode_clock,
                                   reference=self.baseline, raw=self.raw, paid=result.reward, **self.commitment))
            return executed, result

    def observe_action(self, state, remaining, abort=False):
        command = choose(self, state, remaining, abort)
        if world is not None:
            world.pending_scope_action = dict(local=self.local, supported=state[-1], abort=abort, command=command)
        return command

    def collect_arm(episode, service, namespace):
        nonlocal arm
        arm = service
        return collect(episode, service, namespace)

    with (patch.object(panel, 'Episodes', Observed), patch.object(learner.Candidate, 'action', observe_action),
          patch.object(learner, 'collect', collect_arm)):
        actual = evaluate(panel.__name__, identity)
    replayed = (json.dumps(actual, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n').encode()
    expected_arms = {key for key, trace in signed['arms'].items() if trace['any_raw_loss']}
    if replayed != serialized or {loss['arm'] for loss in losses} != expected_arms:
        raise ValueError('the observed replay must reproduce the signed history and operating losses')
    return dict(family=identity[0], law=identity[1], draw=identity[2], change=signed['switch'],
                signed_sha256=sha256(serialized).hexdigest(), losses=losses)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    cases = audit.cases(args.source, design)
    write_json(args.output, [replay(identity, signed, serialized)
                            for identity, (signed, serialized) in sorted(cases.items())])
