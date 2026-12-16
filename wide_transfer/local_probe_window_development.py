"""Test local representation fitting on fixed prefixes of the same protected pulses."""

import argparse
from dataclasses import replace
from itertools import product
from pathlib import Path
from statistics import mean
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import reused_feedback_probes_development as paired
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.local_dynamics_geometry_development import independent_value
from wide_transfer.span_checked_feedback_development import PROBE_STEPS, WORLDS


ARMS = ("frozen", "full_window", "local_window")
DRAWS = range(1059900, 1059908)
SHARDS = 4
SMOKE = 1059960


class PrefixFit(paired.SharedProbeFit):
    def __init__(self, *args, local, **kwargs):
        super().__init__(*args, **kwargs)
        self.local = local

    def from_probes(self):
        captured = self.probes
        if self.local and captured:
            self.probes = [replace(trial, trace=trial.trace[:PROBE_STEPS]) for trial in captured]
        try:
            return super().from_probes()
        finally:
            self.probes = captured


def compare(family, mode, draw):
    seed = f"local-probe-window:{family}:{draw}"
    for arm in ARMS:
        fitted = []
        common_arm = "frozen" if arm == "frozen" else "history_portfolio"

        def create(interface, model_seed, baseline, enable_feedback, method, chosen):
            candidate = PrefixFit(interface, model_seed, baseline, enable_feedback, method, chosen, local=arm == "local_window")
            fitted.append(candidate)
            return candidate

        with patch.object(paired, "ARMS", (common_arm,)), patch.object(paired, "SharedProbeFit", side_effect=create):
            outcome, = paired.compare(family, mode, draw)
        first = fitted[0] if fitted else None
        options = {name: DeadlineController(policy) for name, policy in (first.windows or {}).items()} if first is not None else {}
        make = WORLDS[family]
        best = max(sorted(options), key=lambda name: independent_value(make, family, "stationary", seed, options[name], "rank", 8),
                   default=None)
        score = independent_value(make, family, "stationary", seed, options[best], "validate", 16) if best is not None else .25
        yield dict(outcome, arm=arm, independently_ranked=len(options), bank_value=score)


def study(family, shard, output, smoke):
    modes = ("stationary",) if smoke else paired.REGIMES
    draws = (SMOKE,) if smoke else DRAWS[shard::SHARDS]
    rows = [row for mode, draw in product(modes, draws) for row in compare(family, mode, draw)]
    cells = []
    for mode, arm in product(modes, ARMS):
        group = [row for row in rows if (row["regime"], row["arm"]) == (mode, arm)]
        cells.append(dict(family=family, regime=mode, arm=arm, draws=len(group),
                          **{k: sum(row[k] for row in group) for k in ("initial_window", "clock_window", "final_window", "paid_loss")},
                          **{k: mean(row[k] for row in group) for k in ("independently_ranked", "bank_value", "initial_return", "clock_return", "final_return")}))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    write_csv(output / "local-probe-window.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=WORLDS, required=True)
    parser.add_argument("--shard", type=int, choices=range(SHARDS), default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    study(**vars(parser.parse_args()))
