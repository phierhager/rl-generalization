"""Identify which transient readings govern local effects on a rooted graph."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from statistics import mean
from unittest.mock import patch

from wide_transfer import evidence_selected_control as discovery
from wide_transfer import public_ordered_composition as composition
from wide_transfer import public_partial_roles as partial
from wide_transfer import public_role_graph as graph
from wide_transfer import public_role_interventions as interventions


class TreeRoles(interventions.AlternatingRoles):
    def __init__(self, model, levels, drives, idle, fallback, seed):
        super().__init__(model, range(len(levels)), drives, idle, fallback, seed)
        self.roles = {word: levels[role] % 2 for role, group in enumerate(model[-1]) for word in group}


@dataclass(frozen=True)
class Survey:
    model: tuple
    links: tuple
    slots: tuple
    drives: tuple
    response: tuple
    uniform: object


def survey(trials, fallback, commands, seed):
    sampler = discovery.base.exploration
    source = interventions.histories(trials, sampler.Nonrepeating(commands, fallback=fallback, seed=f'{seed}:source'),
                                     composition.SOURCE, 'tree_source')
    model = partial.fit(tuple(path for path, _ in source))
    if not model or len(source) != composition.SOURCE:
        return None
    uniform = sampler.Uniform(commands, fallback=fallback, seed=f'{seed}:uniform')
    response = interventions.histories(trials, uniform, composition.RESPONSE // 2, 'tree_links')
    if len(response) != composition.RESPONSE // 2:
        return None

    def recorded(rows, frame):
        return partial.response_counts(rows, frame, recover_single=True)

    with patch.object(graph, 'responses', recorded):
        links, drives = graph.learn_links(model, response, commands)
    slots = graph.early_pairs(source, model[0], model[-1])
    if not depths(links) or not slots:
        return None
    return Survey(model, links, slots, drives, response, uniform)


def resolve(trials, fitted, fallback, commands, idle, seed):
    model, links, slots, drives = fitted.model, fitted.links, fitted.slots, fitted.drives
    policy = fitted.uniform
    if idle in commands and idle not in drives:
        policy = TreeRoles(model, depths(links), drives, idle, fallback, f'{seed}:tree-directed')
    response = interventions.histories(trials, policy, composition.RESPONSE // 2, 'tree_cues')
    if len(response) != composition.RESPONSE // 2:
        return {}
    counts = [partial.response_counts(fitted.response[fold::2], model, recover_single=True) for fold in (0, 1)]
    charts = graph.observation_charts(model[-1], links, *counts, drives)
    cohorts = [observations(response[fold::2], model, links, charts, slots, drives, idle) for fold in (0, 1)]
    return bind_cues(cohorts, links, slots, drives)


def depths(links):
    if not links or links.count(None) != 1 or -1 in links:
        return ()
    levels = []
    for role in range(len(links)):
        ancestors = set()
        while role is not None and role not in ancestors:
            if not 0 <= role < len(links):
                return ()
            ancestors.add(role)
            role = links[role]
        if role is not None:
            return ()
        levels.append(len(ancestors) - 1)
    return tuple(levels)


def observations(histories, model, links, charts, slots, drives, idle):
    start, stop, period, roles = model
    role_of = {word: index for index, group in enumerate(roles) for word in group}
    table = defaultdict(list)
    for path, actions in partial.complete_fragments(histories, model):
        previous, pending = {}, {}
        for age, (reading, command) in enumerate(zip(path[start:stop], actions[start:stop], strict=True)):
            if age % period == 0:
                previous_frame = previous.copy()
            role = role_of[reading]
            parent = links[role]
            for measured in (role, parent):
                chart = charts.get((role, measured))
                if chart is not None and measured in pending:
                    for lag, drive in enumerate(pending.pop(measured)):
                        if drive in drives:
                            for index, (time, _) in enumerate(slots):
                                table[measured, index, lag, path[time], drive].append(reading in chart)
            pending.pop(role, None)
            if parent is not None and command == idle:
                pending[role] = previous.get(parent), previous_frame.get(parent)
            previous[role] = command
    return table


def cue_scores(cohort, role, slots, drives):
    scores = []
    for index, (_, words) in enumerate(slots):
        alternatives = []
        for lag in (0, 1):
            groups = [[cohort[role, index, lag, word, drive] for drive in drives] for word in words]
            if min(len(outcomes) for pair in groups for outcomes in pair) >= 8:
                first, second = (mean(left) - mean(right) for left, right in groups)
                alternatives.append((first - second, lag))
        if alternatives:
            value, lag = max(alternatives, key=lambda item: abs(item[0]))
            scores.append((abs(value), index, words[value < 0], lag))
    return sorted(scores, reverse=True)


def bind_cues(cohorts, links, slots, drives):
    assignments = {}
    for role, parent in enumerate(links):
        if parent is None:
            continue
        discovery, confirmation = (cue_scores(cohort, role, slots, drives) for cohort in cohorts)
        if len(discovery) < 2 or len(confirmation) < 2:
            continue
        first, second = discovery[0], confirmation[0]
        separated = min(first[0] - discovery[1][0], second[0] - confirmation[1][0])
        if first[1:3] == second[1:3] and min(first[0], second[0]) >= .30 and separated >= .12:
            assignments[role] = first[1], first[2], first[3], second[3]
    claims = Counter(item[0] for item in assignments.values())
    return {role: item for role, item in assignments.items() if claims[item[0]] == 1}
