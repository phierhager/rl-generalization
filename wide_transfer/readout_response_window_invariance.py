"""Test reply-time equivalence and an indistinguishable objective change."""

import argparse
from pathlib import Path
from statistics import mean
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import persistent_event_external_panel as fixture
from wide_transfer import readout_response_window_external_panel as design


DRAWS = 192


class WindowWitness(design.Witness):
    """Use the known stationary decision rule with a three-step reply window."""

    def advance(self, state, action, observation):
        age, cue, values, pending = state
        age += 1
        if cue in self.task.source_cues:
            source = self.task.source_cues.index(cue)
            if action == self.task.requests[source]:
                pending = source, age-1
        if age % self.task.period == 0:
            values, pending = (None, None), None
        if pending is not None and observation in self.task.report_tokens:
            source, issued = pending
            if 1 <= age-issued <= 3:
                values = (*values[:source], self.task.report_tokens.index(observation), *values[source+1:])
                pending = None
        return age, observation, values, pending


def projected(public, task):
    cue, path = public
    query = None
    events = []
    for age, (command, following) in enumerate(path):
        if cue in task.source_cues:
            source = task.source_cues.index(cue)
            if command == task.requests[source]:
                query = source, age
                events.append(('query', source))
        if age % task.period in task.decision_slots:
            events.append(('commitment', cue, command))
        if following in task.report_tokens:
            if query is None or not 1 <= age+1-query[1] <= 3:
                raise ValueError('a witness reply must have one recent producing action')
            events.append(('reply', query[0], following))
            query = None
        cue = following
    return tuple(events)


def report(output):
    rows = []
    with patch.multiple(fixture, Episodes=design.Episodes, FAMILIES=design.FAMILIES, ceiling=design.ceiling):
        for family in design.NOMINATIONS:
            task = design.TASKS[family]
            outcomes = []
            for draw in range(DRAWS):
                seed = f'{design.NAMESPACE}:independent-invariance-witness:{family}:{draw}'
                trials = [fixture.fixed_trial(family, law, seed, WindowWitness(family, 'stationary'), 0)
                          for law in ('stationary', 'dynamics', 'objective')]
                old, timing, objective = trials
                outcomes.append(dict(literal_timing=old.public==timing.public,
                                     projected_timing=projected(old.public,task)==projected(timing.public,task),
                                     payoff_timing=old.raw==timing.raw, literal_objective=old.public==objective.public,
                                     equal_objective=old.raw==objective.raw, stationary=old.raw,
                                     timing=timing.raw, objective=objective.raw))
            factor = task.ceiling-task.baseline
            comparisons = {key:sum(row[key] for row in outcomes) for key in (
                'literal_timing', 'projected_timing', 'payoff_timing', 'literal_objective', 'equal_objective')}
            gains = {f'{key}_gain':(mean(row[key] for row in outcomes)-task.baseline)/factor
                     for key in ('stationary','timing','objective')}
            rows.append(dict(family=family, draws=DRAWS, **comparisons, **gains))
    write_csv(output, rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    report(parser.parse_args().output)
