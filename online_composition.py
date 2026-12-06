"""Compose candidate subplans from observed, cue-conditioned transitions."""

from collections import Counter, defaultdict, deque

from online_event import PhasePlan, event_segments
from online_motif.study import Motif
from online_replay import PrefixArchive
from online_study.experiment import identifier
from online_study.learning import signature


def transition_evidence(segments, width):
    openings = defaultdict(Counter)
    transitions = defaultdict(lambda: defaultdict(Counter))
    for episode in segments:
        anchor = observation = episode["observation"]
        previous, last_action = -1, -1
        opening = None
        for _, action, outcome, _ in episode["steps"]:
            result = signature(outcome)
            successor = (result[0], action, observation)[:width]
            if opening is None:
                opening = anchor, action, result
                openings[anchor, action][result] += 1
            else:
                context = (observation, last_action, previous)[:width]
                transitions[opening][context, action][result, successor] += 1
            previous, observation, last_action = observation, result[0], action
    return openings, transitions


def shortest_return(anchor, opening, width, evidence):
    opener, result = opening
    if result[0] == anchor and result[1] > 0:
        return (opening,)
    edges = defaultdict(list)
    for (context, action), samples in evidence.items():
        (outcome, successor), count = samples.most_common(1)[0]
        if 5 * count >= 4 * samples.total():
            edges[context].append((action, outcome, successor))
    start = (result[0], opener, anchor)[:width]
    frontier = deque([(start, (opening,))])
    visited = {start}
    while frontier:
        context, prefix = frontier.popleft()
        for action, outcome, successor in edges[context]:
            route = (*prefix, (action, outcome))
            if outcome[0] == anchor and outcome[1] > 0:
                return route
            if successor not in visited:
                frontier.append((successor, route))
                visited.add(successor)
    return None


def compose(episodes, interface, reference):
    """Use only segments before the first observed productive return."""
    segments, _ = event_segments(episodes, interface.fallback)
    candidates = []
    for width in (1, 2, 3):
        openings, transitions = transition_evidence(segments[0], width)
        for (anchor, opener), cues in openings.items():
            paths = {}
            estimated = 0.0
            outcome_counts = Counter()
            for result, count in cues.items():
                outcome_counts[result[0]] += count
            for result, count in cues.items():
                # The controller can branch on observation, so uncertain opening outcomes
                # must have one dominant signature for it to be able to guard the route.
                if 5 * count < 4 * outcome_counts[result[0]]:
                    estimated += count * reference
                    continue
                route = shortest_return(anchor, (opener, result), width, transitions[anchor, opener, result])
                if route is None:
                    estimated += count * reference
                    continue
                paths[result[0]] = route
                reward = route[-1][1][1]
                estimated += count * min(1.0, interface.horizon // len(route) * reward)
            if paths:
                motif = Motif(anchor, interface.fallback, opener, tuple(sorted(paths.items())))
                candidates.append((estimated / cues.total(), PhasePlan(interface.fallback, motif, ())))
    return sorted(candidates, key=lambda row: -row[0])


def expand(policies, bank, candidates):
    generated, records = {}, {}
    seen = {record["sha"] for record in bank.values()}
    for estimate, candidate in candidates:
        data = candidate.record()
        digest = identifier(data)
        if digest in seen:
            continue
        seen.add(digest)
        name = f"composed-{len(generated) + 1}"
        generated[name] = candidate
        records[name] = dict(data=data, sha=digest, forecast=estimate)
        if len(generated) == 2:
            break
    return {**generated, **policies}, {**records, **bank}


class RefiningArchive(PrefixArchive):
    """Share visits unless the same observable context predicts different outcomes."""

    def __init__(self, actions, rng):
        super().__init__(actions, rng)
        self.outcomes = defaultdict(set)

    def follow(self, environment, anchor, horizon, budget, _prefix, _branch, steps, tape, _deliveries):
        opener, cue = tape[0]
        for index in range(1, min(horizon, 16)):
            if environment.spent >= budget:
                break
            previous_action, previous_result = tape[-1]
            coarse = anchor, opener, cue[0], previous_result[0]
            refined = (*coarse, previous_action)
            ambiguous = any(len(self.outcomes[coarse, action]) > 1 for action in self.actions)
            context = refined if ambiguous else coarse
            fewest = min(self.visits[context, action] for action in self.actions)
            action = self.rng.choice([action for action in self.actions if self.visits[context, action] == fewest])
            executed, outcome = environment.step(action)
            result = signature(outcome)
            self.visits[coarse, executed] += 1
            self.visits[refined, executed] += 1
            self.outcomes[coarse, executed].add(result)
            tape.append((executed, result))
            steps.append((horizon - index, executed, outcome))
            if outcome.done:
                break
