"""Verify exact scorers against the simulator adapters on disjoint fixtures."""

from online_study.learning import Controller, Representation
from wide_transfer.evidence_panel import EMPTY_BOARD, EvidenceEpisodes, board_after, board_oracle, memory_value
from wide_transfer.panel import FALLBACK


def verify_adapters():
    if board_after(EMPTY_BOARD, 0, "stationary", False)[0][0] != 1 / 8:
        raise ValueError("the empty board must have eight equally likely native opponent replies")
    if not 0.9 < board_oracle("stationary") <= 1 + 1e-12:
        raise ValueError("board optimum is outside the expected legal range")
    env = EvidenceEpisodes("memory_chain", "stationary", 0, "adapter-contract")
    try:
        env.task.forced = (0, 1), 0
        env.reset()
        observations = set()
        for time in range(env.interface.horizon):
            _, outcome = env.step(0)
            if outcome.done != (time == env.interface.horizon - 1):
                raise ValueError("native memory episode ends outside the registered clock")
            observations.add(outcome.observation)
        if outcome.reward != 1.0:
            raise ValueError("the native memory answer disagrees with the given cue")
        if len(observations) < env.interface.horizon - 2:
            raise ValueError("the memory observation lost its native clock")
        fallback = Controller(Representation(), FALLBACK)
        if memory_value(fallback, "stationary") != 0.25:
            raise ValueError("the exact memory scorer failed on retreat")
    finally:
        env.close()


if __name__ == "__main__":
    verify_adapters()
