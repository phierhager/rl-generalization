"""Run the protected learning and certificate contract on Gymnasium FrozenLake."""

from dataclasses import dataclass
from functools import cached_property, lru_cache
from math import log
from random import Random

from online_event import execute
from online_split_audit import REFERENCE_TRIALS, log_evidence, lower_mean
from online_study.experiment import Interaction, UNINFORMATIVE, identifier
from online_study.learning import Controller, PairedAudit
from online_study.worlds import Interface, Outcome, REFERENCE_RETURN


GYMNASIUM_VERSION = "1.2.3"
METHODS = ("uniform", "directed")


@dataclass(frozen=True)
class Spec:
    size: int
    slippery: bool
    seed: int
    generated: bool = True
    success_rate: float = 1 / 3

    @property
    def horizon(self):
        return {4: 100, 8: 200}[self.size]

    @cached_property
    def tokens(self):
        rng = Random(f"frozen-lake-observations-v1:{self.size}:{self.seed}")
        return tuple(rng.sample(range(self.size ** 2), self.size ** 2))

    @cached_property
    def actions(self):
        rng = Random(f"frozen-lake-actions-v1:{self.size}:{self.seed}")
        return tuple(rng.sample(range(5), 5))

    @property
    def interface(self):
        protected = tuple(sorted(self.actions))
        return Interface(self.horizon, self.actions[-1], protected, protected)

    def native(self):
        import gymnasium as gym
        from gymnasium.envs.toy_text.frozen_lake import generate_random_map

        if gym.__version__ != GYMNASIUM_VERSION:
            raise RuntimeError(f"external study requires Gymnasium {GYMNASIUM_VERSION}")
        layout = generate_random_map(self.size, seed=self.seed) if self.generated else None
        return gym.make("FrozenLake-v1", map_name=f"{self.size}x{self.size}", desc=layout,
                        is_slippery=self.slippery, success_rate=self.success_rate, max_episode_steps=self.horizon)


class LakeEpisodes:
    """Hide native action and observation IDs and add a reference stop action."""

    def __init__(self, spec, seed):
        self._native = spec.native()
        self._rng = Random(seed)
        self._tokens = spec.tokens
        self._actions = spec.actions
        self._active = False
        self._observation = None
        self.interface = spec.interface
        self.spent = 0
        self.blocked = 0
        self.violations = 0

    def reset(self):
        if self._active:
            raise RuntimeError("finish or truncate the current episode before reset")
        state, _ = self._native.reset(seed=self._rng.getrandbits(64))
        self._active = True
        self._observation = self._tokens[state]
        self.spent += 1
        return self._observation

    def step(self, action):
        if not self._active:
            raise RuntimeError("reset before stepping")
        executed = action if action in self.interface.protected else self.interface.fallback
        self.blocked += executed != action
        self.spent += 1
        if executed == self.interface.fallback:
            self._active = False
            return executed, Outcome(self._observation, REFERENCE_RETURN, 0, True)
        next_state, reward, terminated, truncated, _ = self._native.step(self._actions.index(executed))
        self._observation = self._tokens[next_state]
        self._active = not (terminated or truncated)
        return executed, Outcome(self._observation, float(reward), 0, not self._active)

    def truncate(self):
        self._active = False

    def close(self):
        self._native.close()


def learn(spec, seed, method, budget):
    environment = LakeEpisodes(spec, f"probe:{seed}")
    try:
        learner = Interaction(environment, seed, UNINFORMATIVE, method, lambda _: None)
        learner.episode(2, "reference", learner.reference)
        learner.probe(budget)
        policy, forecast = learner.propose()
        return policy, forecast, environment.spent, environment.blocked
    finally:
        environment.close()


def audit(policy, spec, seed, budget):
    """Apply the same two independent bounded-mean bets to external returns."""
    candidate = LakeEpisodes(spec, f"candidate:{seed}")
    fallback = LakeEpisodes(spec, f"reference:{seed}")
    alpha = PairedAudit(1).alpha / 2
    values, references = [], []
    upper, bound = 1.0, 0.0
    try:
        count = min(REFERENCE_TRIALS, max(0, (budget - spec.horizon - 1) // 2))
        for _ in range(count):
            fallback.reset()
            references.append(fallback.step(fallback.interface.fallback)[1].reward)
        if references:
            upper = 1 - lower_mean([1 - value for value in references], alpha)
        while upper < 1 and candidate.spent + fallback.spent + spec.horizon + 1 <= budget:
            observation = candidate.reset()
            values.append(execute(policy, observation, spec.horizon, lambda action, _: candidate.step(action)[1]))
            if log_evidence(values, upper) > -log(alpha):
                bound = lower_mean(values, alpha, upper) - upper
                if bound > 0:
                    break
        return dict(bound=bound, upper=upper, candidate_returns=values, reference_returns=references,
                    spent=candidate.spent + fallback.spent, blocked=candidate.blocked + fallback.blocked)
    finally:
        candidate.close()
        fallback.close()


def evaluate(spec, policy):
    """Only the evaluator sees the native transition table and initial law."""
    environment = spec.native()
    try:
        native = environment.unwrapped
        outcomes = native.P
        start = native.initial_state_distrib
        decoded = {token: native_action for native_action, token in enumerate(spec.actions[:-1])}
        representation = policy.representation
        fallback = spec.interface.fallback

        @lru_cache(maxsize=None)
        def exact(state, context, remaining, abort=False):
            action = policy.action(context, remaining, abort)
            if action == fallback:
                return REFERENCE_RETURN
            if action not in decoded:
                raise ValueError("frozen policy exceeds its external action envelope")
            value = 0.0
            for likelihood, successor, reward, done in outcomes[state][decoded[action]]:
                continuation = 0.0
                if not done and remaining > 1:
                    seen = spec.tokens[successor]
                    next_context = representation.advance(context, action, seen)
                    mismatch = policy.contradiction(context, action, Outcome(seen, reward, 0, False))
                    continuation = exact(successor, next_context, remaining - 1, mismatch)
                value += likelihood * (reward + continuation)
            return value

        initial = [(i, likelihood) for i, likelihood in enumerate(start) if likelihood > 0]
        candidate = sum(p * exact(i, representation.start(spec.tokens[i]), spec.horizon) for i, p in initial)
        oracle = [0.0] * len(outcomes)
        for _ in range(spec.horizon):
            oracle = [max(REFERENCE_RETURN, *(sum(p * (reward + (0.0 if done else oracle[successor]))
                                                  for p, successor, reward, done in options)
                                               for options in outcomes[state].values()))
                      for state in range(len(outcomes))]
        return candidate, sum(p * oracle[i] for i, p in initial)
    finally:
        environment.close()


def freeze(spec, fit_budget=2048, budget=4096):
    seed = f"external-frozen-lake:{spec.size}:{spec.seed}"
    arms = {}
    for method in METHODS:
        policy, forecast, steps, blocked = learn(spec, seed, method, fit_budget)
        record = policy.record()
        confirmation = audit(policy, spec, f"confirmation:{seed}", budget - steps)
        arms[method] = dict(data=record, sha=identifier(record), forecast=forecast["gain"],
                            fit_steps=steps, blocked=blocked + confirmation["blocked"], audit=confirmation)
    return arms


def score(spec, arms, budget=4096):
    rows = []
    for method, arm in arms.items():
        if identifier(arm["data"]) != arm["sha"] or arm["fit_steps"] + arm["audit"]["spent"] > budget:
            raise ValueError("external candidate freeze or interaction ledger does not match")
        value, oracle = evaluate(spec, Controller.restore(arm["data"], spec.horizon))
        approved = arm["audit"]["bound"] > 0
        gain = value - REFERENCE_RETURN
        ceiling = oracle - REFERENCE_RETURN
        rows.append(dict(size=spec.size, slippery=spec.slippery, seed=spec.seed, method=method, oracle=oracle,
                         selected_value=value, forecast=arm["forecast"], approved=approved, harm=approved and gain < -1e-12,
                         certified=gain if approved else 0.0,
                         oracle_fraction=(gain if approved else 0.0) / ceiling if ceiling > 1e-12 else None,
                         fit_steps=arm["fit_steps"], audit_steps=arm["audit"]["spent"],
                         audit_trials=len(arm["audit"]["candidate_returns"]), blocked=arm["blocked"]))
    return rows
