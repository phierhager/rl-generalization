"""Replay the preceding learner on the fixed paired qualification subset."""

from wide_transfer.public_response_comparison import POINTS, include
from wide_transfer.public_response_evaluation import PublicResponseEvaluation
from wide_transfer.study import ticket_at


def replay(design, row):
    family, regime, draw, switch = (row[key] for key in ("family", "regime", "draw", "switch"))
    if not design.families[family].qualified or not include(draw):
        return None
    previous = PublicResponseEvaluation(design.namespace, design.families, design.construct, design.regimes,
                                         design.oracle_bracket, design.enforced_floor)
    seed = f"{design.namespace}:{family}:{draw}"
    learned, _ = previous.learn(family, regime, seed, switch, True)
    keys = (learned["initial"], ticket_at(learned["tickets"], row["clock"]["time"]),
            ticket_at(learned["tickets"], row["cutoff"]))
    values = {point: previous.score(family, law, seed, learned["records"].get(key))["value"]
              for point, law, key in zip(POINTS, ("stationary", regime, regime), keys, strict=True)}
    return dict(values=values, paid_loss=learned["paid"]["loss"], task_commands=learned["paid"]["task_commands"],
                active=dict(zip(POINTS, (key is not None for key in keys), strict=True)))
