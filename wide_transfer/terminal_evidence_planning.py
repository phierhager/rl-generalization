"""Plan through categorical public transitions with learned terminal credit."""

from collections import Counter, defaultdict
from statistics import mean


TRANSITION_PRIOR = 3.
RETURN_PRIOR = 2.
DISCOUNT = .90
MIN_ACTION_SAMPLES = 2


def fit(episodes, fallback):
    """Aggregate action-dependent transitions and centered late-visit payout."""
    center = mean(gain for _,_,gain in episodes)
    transitions = defaultdict(Counter)
    total = defaultdict(Counter)
    late_value, late_count = Counter(),Counter()
    for readings,actions,gain in episodes:
        late = set(readings[len(actions)//2:])
        for token in late:
            late_value[token] += gain-center
            late_count[token] += 1
        for token,command,next_token in zip(readings[:-1],actions,readings[1:],strict=True):
            if command!=fallback:
                transitions[token,command][next_token] += 1
                total[token][next_token] += 1

    reward = {label:late_value[label]/(count+RETURN_PRIOR) for label,count in late_count.items()}
    policy_edges = defaultdict(list)
    for (token,command), counts in sorted(transitions.items()):
        supported = sum(counts.values())
        if supported >= MIN_ACTION_SAMPLES:
            pooled = total[token]
            denominator = sum(pooled.values())
            weights = tuple((dest,(counts[dest]+TRANSITION_PRIOR*frequency/denominator)/(supported+TRANSITION_PRIOR))
                            for dest,frequency in sorted(pooled.items()))
            policy_edges[token].append((command,weights))
    return dict(policy_edges),reward


def plan(edges, reward, horizon):
    """Use the same estimated local effects and vary only backup depth."""
    values = {}
    actions = {}
    for _ in range(horizon):
        updated = {}
        for token, candidates in edges.items():
            estimates = [(sum(prob*(reward.get(dest,0.)+DISCOUNT*values.get(dest,0.)) for dest,prob in weights),command)
                         for command,weights in candidates]
            value, command = max(estimates,key=lambda pair:(pair[0],-pair[1]))
            updated[token] = value
            actions[token] = command
        values = updated
    return tuple(sorted((token,command) for token,command in actions.items()
                        if len(edges[token])>1 and abs(values[token])>1e-12))


class Feedback:
    guards = {}

    def __init__(self, reference, decisions, evidence):
        self.reference, self.representation = reference,self
        self.fallback, self.evidence = reference.fallback,evidence
        self.table = dict(decisions)

    def start(self, observation):
        token = observation[0] if self.evidence else observation
        return token,self.reference.representation.start(token)

    def advance(self, state, action, observation):
        token = observation[0] if self.evidence else observation
        return token,self.reference.representation.advance(state[1],action,token)

    def action(self, state, remaining, abort=False):
        if abort:
            return self.fallback
        token, reference = state
        return self.table[token] if token in self.table else self.reference.action(reference,remaining)
