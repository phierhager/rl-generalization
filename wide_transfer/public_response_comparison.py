"""Isolate the added feedback against the preceding learner on matched draws."""

from statistics import mean

from online_split_audit import lower_mean
from wide_transfer.adaptive_structure_evaluation import AdaptiveStructureEvaluation
from wide_transfer.continual_evaluation import RECOVERY
from wide_transfer.study import ticket_at


POINTS = ("initial", "sampled", "final")
STRIDE = 4


def include(draw):
    return draw % STRIDE == 0


def replay(design, row):
    family, regime, draw, switch = (row[key] for key in ("family", "regime", "draw", "switch"))
    if not design.families[family].qualified or not include(draw):
        return None
    prior = AdaptiveStructureEvaluation(design.namespace, design.families, design.construct, design.regimes,
                                        design.oracle_bracket, design.enforced_floor)
    seed = f"{design.namespace}:{family}:{draw}"
    learned, _ = prior.learn(family, regime, seed, switch, True)
    keys = (learned["initial"], ticket_at(learned["tickets"], row["clock"]["time"]),
            ticket_at(learned["tickets"], row["cutoff"]))
    modes = ("stationary", regime, regime)
    values = {point: prior.score(family, law, seed, learned["records"].get(key))["value"]
              for point, law, key in zip(POINTS, modes, keys, strict=True)}
    return dict(values=values, paid_loss=learned["paid"]["loss"], task_commands=learned["paid"]["task_commands"],
                active=dict(zip(POINTS, (key is not None for key in keys), strict=True)))


def summarize(rows, draws, compared_cells):
    paired = [row for row in rows if row.get("previous_response_comparison") is not None]
    expected = {draw for draw in draws if include(draw)}
    if not paired or len(paired) != len(expected) or {row["draw"] for row in paired} != expected:
        raise ValueError("incomplete paired comparison against the preceding learner")
    current = [(row["checkpoints"]["initial"]["value"], row["clock"]["value"], row["checkpoints"][str(RECOVERY)]["value"])
               for row in paired]
    old = [row["previous_response_comparison"] for row in paired]
    tail = .05 / (len(POINTS) * compared_cells)
    result = dict(family=rows[0]["family"], regime=rows[0]["regime"], n=len(paired),
                  previous_paid_losses=sum(item["paid_loss"] for item in old),
                  current_paid_losses=sum(row["learner"]["paid"]["loss"] for row in paired))
    for index, point in enumerate(POINTS):
        before, after = [item["values"][point] for item in old], [values[index] for values in current]
        deltas = [new - original for original, new in zip(before, after, strict=True)]
        bound = 2 * lower_mean([(value + 1) / 2 for value in deltas], tail) - 1
        result.update({f"{point}_prior": mean(before), f"{point}_current": mean(after),
                       f"{point}_gain": mean(deltas), f"{point}_lower": bound})
    return result
