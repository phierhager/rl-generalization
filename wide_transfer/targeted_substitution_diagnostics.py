"""Measure the scope for gain and displacement in the ranked comparison."""

import argparse
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer.targeted_substitution_control import DRAWS, effective_change, mean_lower_signed, originals, panel


def report(source, output):
    data = originals(source)
    tail = .05 / (6 * len(data) // 3)
    results = []
    for family in panel.WITNESSES:
        baseline = panel.FAMILIES[family].baseline
        width = 1 - baseline
        for law in panel.regimes(family):
            ranked = [data[family, law, "ranked_half"][draw] for draw in DRAWS]
            random = [data[family, law, "random_half"][draw] for draw in DRAWS]
            if any(a["ranking_available"] != b["ranking_available"] or a["resets_digest"] != b["resets_digest"]
                   for a, b in zip(ranked, random, strict=True)):
                raise ValueError("paired policies must share the fitted ranking and independent resets")
            reference_gain = [float(row["reference"]) - baseline for row in ranked]
            gain_delta = [float(a["released"]) - float(b["released"])
                          for a, b in zip(ranked, random, strict=True)]
            action_delta = [effective_change(a) - effective_change(b) for a, b in zip(ranked, random, strict=True)]
            ceiling_gap = [1. - float(row["released"]) - .05 * ref
                           for row, ref in zip(random, reference_gain, strict=True)]
            headroom_upper = -mean_lower_signed([-value for value in ceiling_gap], -width, .05 * width, tail)
            relative_lower = mean_lower_signed(gain_delta, -width, width, tail)
            change_lower = mean_lower_signed(action_delta, -1., 1., tail)
            weak_gain = mean_lower_signed([gain + .02 * ref for gain, ref in zip(gain_delta, reference_gain, strict=True)],
                                         -width, 1.02 * width, tail)
            masked_effects = [value for value, row in zip(gain_delta, ranked, strict=True)
                              if row["ranking_available"] == "True"]
            results.append(dict(
                family=family, regime=law, draws=len(ranked), ranking_draws=len(masked_effects),
                mean_gain_delta=mean(gain_delta), gain_delta_lower=relative_lower,
                gain_delta_when_ranked=mean(masked_effects) if masked_effects else None,
                mean_change_delta=mean(action_delta), change_delta_lower=change_lower,
                ceiling_margin_upper=headroom_upper, gain_target_above_ceiling=headroom_upper < 0.,
                gain_noninferiority_lower=weak_gain, positive_displacement_noninferior_gain=weak_gain >= 0 and change_lower >= .025,
            ))
    output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(output, results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    report(**vars(parser.parse_args()))
