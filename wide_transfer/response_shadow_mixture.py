"""Estimate how much of an archived gain remains under certified single-episode loss limits."""

import argparse
from dataclasses import dataclass
from pathlib import Path
from random import Random
from statistics import mean

import numpy as np
from scipy.optimize import linprog

from confirmatory.study import write_csv
from online_split_audit import lower_mean
from wide_transfer import response_generalization_panel as design
from wide_transfer.adaptive_bank_headroom import bank_keys
from wide_transfer.certified_feedback_switch_study import DRAWS
from wide_transfer.continual_evaluation import TOTAL
from wide_transfer.core import episode
from wide_transfer.monitored_stage_counts import verified_shard
from wide_transfer.public_readout_development import expose_public
from wide_transfer.public_response_learner import restore
from wide_transfer.study import upper_binomial
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.virtual_loss_audit_development import possible_loss


STRIDE, RANK, AUDIT, ASSESSMENT = 8, 16, 256, 64
ERROR, HARM = .01, .04
ARMS = ("pure_joint", "mixture_unconditional", "mixture_joint")


@dataclass(frozen=True)
class Outcome:
    protected: float
    shadow: float
    loss: bool
    exposure: bool
    commands: int


@dataclass(frozen=True)
class Bounds:
    gain: float
    harm: float
    exposure: float


def trials(family, law, seed, record, count):
    if record is None:
        floor = design.FAMILIES[family].baseline
        return [Outcome(floor, floor, False, False, 0)] * count
    native = expose_public(design.NativeEpisodes(family, law, 0, seed))
    try:
        world = CheckedTrials(native)
        floor, fallback = world.interface.fixed_retreat, world.interface.fallback
        policy = restore(record, world.interface)
        cap = world.interface.horizon + 1
        outcomes = []
        for _ in range(count):
            trial = episode(world, world.spent + cap, policy)
            loss = possible_loss(trial, floor, fallback) is not None
            commands = sum(action != fallback for _, action, _ in trial.trace)
            outcomes.append(Outcome(trial.returned, 0. if loss else trial.returned, loss, commands > 0, commands))
        if native.blocked:
            raise ValueError("the virtual-loss replay requested a command outside the catalogue")
        return outcomes
    finally:
        native.close()


def shortlist(ranks, floor):
    if not ranks:
        return ()

    def shadow(key):
        return mean(row.shadow for row in ranks[key])

    def loss(key):
        return sum(row.loss for row in ranks[key])

    order = list(dict.fromkeys((max(ranks, key=lambda key: mean(r.protected for r in ranks[key])),
                                max(ranks, key=shadow),
                                max(ranks, key=lambda key: (shadow(key) - floor) / (loss(key) + 1)))))
    return tuple(order)


def mixture(bounds, arm):
    gain = np.array([item.gain for item in bounds])
    harm = np.array([item.harm for item in bounds])
    act = np.array([item.exposure for item in bounds])
    if arm == "pure_joint":
        allowed = [i for i, item in enumerate(bounds) if item.harm <= HARM and item.harm <= HARM * item.exposure]
        chosen = max(allowed, key=lambda i: gain[i])
        return np.eye(len(bounds))[chosen]
    rows, caps = [harm], [HARM]
    if arm == "mixture_joint":
        rows.append(harm - HARM * act)
        caps.append(0.)
    solution = linprog(-gain, A_ub=rows, b_ub=caps, A_eq=[np.ones(len(bounds))], b_eq=[1.], bounds=(0., 1.), method="highs")
    if not solution.success:
        raise ValueError("the archived mixture did not find the feasible reference policy")
    weights = solution.x
    if np.any(np.array(rows) @ weights > np.asarray(caps) + 1e-9) or abs(weights.sum() - 1) > 1e-9:
        raise ValueError("the mixture exceeded its certified loss budget")
    return weights if weights @ gain > 1e-10 else np.eye(len(bounds))[0]


def compare(row):
    family, law, draw = row["family"], row["regime"], row["draw"]
    floor = design.FAMILIES[family].baseline
    seed = f"response-shadow-mixture:{family}:{draw}:{law}"
    learner = row["learner"]
    offered = bank_keys(learner["cycles"][:1])
    ranks = {key: trials(family, law, f"rank:{seed}", learner["records"][key], RANK) for key in offered}
    store = (None, *(learner["records"][key] for key in shortlist(ranks, floor)))
    bounds = [Bounds(0., 0., 0.)]
    tail = ERROR / (3 * max(1, len(store) - 1))
    for record in store[1:]:
        cohort = trials(family, law, f"audit:{seed}", record, AUDIT)
        upper = upper_binomial(sum(x.loss for x in cohort), AUDIT, tail)
        lower = 1 - upper_binomial(sum(not x.exposure for x in cohort), AUDIT, tail)
        bounds.append(Bounds(lower_mean([x.shadow for x in cohort], tail) - floor, upper, lower))
    tests = [trials(family, law, f"assessment:{seed}", record, ASSESSMENT) for record in store]
    fields = ("protected", "shadow", "loss", "exposure", "commands")
    estimates = {field: np.array([mean(getattr(x, field) for x in cohort) for cohort in tests]) for field in fields}
    for arm in ARMS:
        weights = mixture(bounds, arm)
        choice = Random(f"mixture-commitment:{seed}").choices(range(len(weights)), weights)[0]
        gain, harm, act = (float(sum(weight * getattr(item, field) for weight, item in zip(weights, bounds, strict=True)))
                           for field in ("gain", "harm", "exposure"))
        yield dict(family=family, regime=law, draw=draw, arm=arm, offered=len(offered), audited=len(store) - 1,
                   released=gain > 1e-10, live_weight=float(1 - weights[0]), gain_lower=gain, harm_upper=harm,
                   conditional_upper=min(1., harm / act) if act > 0 else None, sampled_loss=tests[choice][0].loss,
                   sampled_exposure=tests[choice][0].exposure,
                   **{field: float(weights @ estimates[field]) for field in fields})


def report(family, directory, output):
    seal = design.lock()
    permitted = {(law, draw) for law in design.regimes(family) for draw in DRAWS if draw % STRIDE == 0}
    seen, rows = set(), []
    for path in sorted(directory.rglob(f"{family}-*.jsonl.gz")):
        shard = int(path.name.removesuffix(".jsonl.gz").rsplit("-", 1)[1])
        if not 0 <= shard < design.SHARDS[family]:
            raise ValueError("the source archive is outside its registered shard partition")
        allowed = set(DRAWS[shard::design.SHARDS[family]])
        _, records = verified_shard(path, seal)
        for row in records:
            identity = row["regime"], row["draw"]
            if identity not in permitted:
                continue
            if (row["family"] != family or row["draw"] not in allowed or identity in seen
                    or row["learner"]["spent"] != TOTAL or row["learner"]["blocked"]):
                raise ValueError("the source archive contains an invalid or duplicate draw")
            seen.add(identity)
            rows.extend(compare(row))
    if seen != permitted:
        raise ValueError("the matched source archive is incomplete")
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / f"{family}-draws.csv", rows)
    cells = []
    for law in design.regimes(family):
        for arm in ARMS:
            subset = [r for r in rows if r["regime"] == law and r["arm"] == arm]
            cells.append(dict(family=family, regime=law, arm=arm, n=len(subset), releases=sum(r["released"] for r in subset),
                              sampled_losses=sum(r["sampled_loss"] for r in subset),
                              sampled_exposures=sum(r["sampled_exposure"] for r in subset),
                              **{field: mean(r[field] for r in subset) for field in ("live_weight", "gain_lower", "harm_upper",
                                 "protected", "shadow", "loss", "exposure", "commands")}))
    write_csv(output / f"{family}-cells.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=tuple(design.WITNESSES), required=True)
    parser.add_argument("--input", type=Path, dest="directory", required=True)
    parser.add_argument("--output", type=Path, required=True)
    report(**vars(parser.parse_args()))
