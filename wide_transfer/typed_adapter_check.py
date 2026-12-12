"""Verify the third panel's exact value and information-set interfaces."""

from online_study.learning import Controller, Representation
from wide_transfer.panel import FALLBACK
from wide_transfer.typed_panel import bid_options, bids_root, exact_value, oracle


def verify_adapters():
    if not bids_root().is_simultaneous_node():
        raise ValueError("the registered Goofspiel card order is deterministic")
    moves = bid_options((), 0, "stationary", False)
    if len(moves) != 5 or any(probability != 0.2 or reward is not None for probability, _, reward in moves):
        raise ValueError("the registered opponent must have five equally likely opening bids")
    reference = Controller(Representation(), FALLBACK)
    for family in ("tiger", "goofspiel"):
        if exact_value(reference, family, "stationary") != 0.25:
            raise ValueError(f"{family} scorer failed on retreat")
        for regime in ("stationary", "dynamics", "objective", "observation", "actions"):
            upper, _ = oracle(family, regime)
            if not 0.5 <= upper <= 1 + 1e-12:
                raise ValueError(f"{family} oracle is outside the expected legal range")


if __name__ == "__main__":
    verify_adapters()
