"""Audit when a public prefix can justify continuing an archived controller."""

import argparse
from dataclasses import dataclass
from math import comb
from pathlib import Path
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from online_split_audit import lower_mean
from wide_transfer import response_generalization_panel as design
from wide_transfer.action_geometry_development import ridge
from wide_transfer.adaptive_bank_headroom import bank_keys
from wide_transfer.certified_feedback_switch_study import DRAWS
from wide_transfer.continual_evaluation import TOTAL
from wide_transfer.core import episode
from wide_transfer.monitored_stage_counts import verified_shard
from wide_transfer.public_readout_development import PublicVector, expose_public
from wide_transfer.public_response_learner import restore
from wide_transfer.response_shadow_mixture import ERROR, HARM, Outcome, RANK, STRIDE
from wide_transfer.study import upper_binomial
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.virtual_loss_audit_development import possible_loss


ARMS = ("whole", "reset_gate", "prefix_gate")
AGES, RISK_THRESHOLDS = (0, 1, 2, 4, 8, 16, 32), (.02, .05, .10, .20, .35, .50, .80, 1.)
OFFSET = 4
FIT, SCREEN, AUDIT, ASSESS = 128, 64, 384, 64
MIN_REACHED = 12
LIFT, LIFT_ERROR = .025, .05


class Replay:
    def __init__(self, traces, floor, fallback):
        self.traces, self.floor, self.fallback = traces, floor, fallback
        self.outcomes = []
        for trace in traces:
            loss = possible_loss(trace, floor, fallback) is not None
            commands = sum(command != fallback for _, command, _ in trace.trace)
            self.outcomes.append(Outcome(trace.returned, 0. if loss else trace.returned, loss, commands > 0, commands))

    @property
    def charged(self):
        return sum(1 + len(trace.trace) for trace in self.traces)

    def readout(self, age):
        indices, values = [], []
        for index, trace in enumerate(self.traces):
            if age >= len(trace.trace) or trace.trace[age][1] == self.fallback:
                continue
            token = trace.observation if age == 0 else trace.trace[age - 1][2].observation
            if isinstance(token, PublicVector):
                indices.append(index)
                values.append(token.public)
        return indices, np.asarray(values)

    def gated(self, age, indices):
        outcomes = self.outcomes.copy()
        for index in indices:
            outcomes[index] = Outcome(self.floor, self.floor, False, age > 0, age)
        return outcomes


@dataclass(frozen=True)
class Forecast:
    age: int
    center: np.ndarray
    scale: np.ndarray
    coefficients: np.ndarray

    def predict(self, replay):
        indices, values = replay.readout(self.age)
        if not indices:
            return np.array([], dtype=int), np.array([]), np.array([])
        design = encoding(values, self.center, self.scale)
        gain, risk = (design @ self.coefficients).T
        return np.asarray(indices), gain, np.clip(risk, 0., 1.)


def encoding(values, center, scale):
    return np.c_[np.ones(len(values)), np.clip((values - center) / scale, -3., 3.)]


def fit_forecast(replay, age):
    indices, values = replay.readout(age)
    if len(indices) < MIN_REACHED or not np.isfinite(values).all():
        return None
    center = values.mean(axis=0)
    scale = np.maximum(values.std(axis=0), 1e-6)
    targets = np.asarray([(replay.outcomes[i].shadow - replay.floor, replay.outcomes[i].loss) for i in indices])
    return Forecast(age, center, scale, ridge(encoding(values, center, scale), targets, 4.))


def continuation_gate(models, replay):
    best_score, winner = (replay.floor, 0), None
    for model in models:
        indices, gains, losses = model.predict(replay)
        for threshold in RISK_THRESHOLDS:
            vetoes = indices[(gains <= 0.) | (losses > threshold)]
            outcomes = replay.gated(model.age, vetoes)
            harms = sum(row.loss for row in outcomes)
            exposed = sum(row.exposure for row in outcomes)
            value = mean(row.shadow for row in outcomes)
            score = (value, exposed)
            if len(vetoes) and exposed and harms <= HARM * exposed and value > replay.floor and score > best_score:
                best_score, winner = score, (model, threshold)
    return winner


def restricted(replay, gate):
    if gate is None:
        return replay.outcomes, 0
    model, threshold = gate
    indices, gains, losses = model.predict(replay)
    vetoes = indices[(gains <= 0.) | (losses > threshold)]
    return replay.gated(model.age, vetoes), len(vetoes)


def audit(outcomes, floor):
    tail = ERROR / (len(ARMS) * 3)
    exposed = sum(row.exposure for row in outcomes)
    losses = sum(row.loss for row in outcomes)
    gain = lower_mean([row.shadow for row in outcomes], tail) - floor
    harm = upper_binomial(losses, len(outcomes), tail)
    conditional = upper_binomial(losses, exposed, tail)
    return gain, harm, conditional


def collect(family, law, seed, record, count):
    native = expose_public(design.NativeEpisodes(family, law, 0, seed))
    try:
        world = CheckedTrials(native)
        interface = world.interface
        policy = restore(record, interface)
        traces = [episode(world, world.spent + interface.horizon + 1, policy) for _ in range(count)]
        replay = Replay(traces, interface.fixed_retreat, interface.fallback)
        if native.blocked or replay.charged != world.spent or len(traces) != count:
            raise ValueError("an archived controller violated its replay limits")
        return replay
    finally:
        native.close()


def compare(row):
    family, law, draw = (row[key] for key in ("family", "regime", "draw"))
    spec = design.FAMILIES[family]
    floor = spec.baseline
    seed = f"prefix-shadow:{family}:{law}:{draw}"
    learner = row["learner"]
    keys = bank_keys(learner["cycles"][:1])
    records = learner["records"]
    priorities, rank_interactions = {}, 0
    for key in keys:
        ranked = collect(family, law, f"rank:{seed}", records[key], RANK)
        rank_interactions += ranked.charged
        priorities[key] = (mean(t.protected for t in ranked.outcomes), mean(t.shadow for t in ranked.outcomes))
    record = records[max(priorities, key=priorities.get)] if priorities else None
    gates = dict.fromkeys(ARMS)
    training = screening = evidence = assessment = None
    if record is not None:
        training = collect(family, law, f"fit:{seed}", record, FIT)
        screening = collect(family, law, f"screen:{seed}", record, SCREEN)
        models = [model for age in AGES if age < spec.horizon - 1 and (model := fit_forecast(training, age)) is not None]
        gates["reset_gate"] = continuation_gate([model for model in models if model.age == 0], screening)
        gates["prefix_gate"] = continuation_gate([model for model in models if model.age > 0], screening)
        evidence = collect(family, law, f"audit:{seed}", record, AUDIT)
        assessment = collect(family, law, f"assess:{seed}", record, ASSESS)
    for arm, gate in gates.items():
        offered = record is not None and (arm == "whole" or gate is not None)
        gain, harm, conditional, vetoes, early_losses = 0., 0., None, 0, 0
        tests = [Outcome(floor, floor, False, False, 0)] * ASSESS
        age, threshold = (gate[0].age, gate[1]) if gate is not None else (None, None)
        if offered:
            audited, _ = restricted(evidence, gate)
            gain, harm, conditional = audit(audited, floor)
            tests, vetoes = restricted(assessment, gate)
            if gate is not None:
                early_losses = sum(outcome.loss and len(trace.trace) <= age for trace, outcome in
                                   zip(assessment.traces, assessment.outcomes, strict=True))
        release = gain > 0. and harm <= HARM and conditional is not None and conditional <= HARM
        protected, shadow = mean(t.protected for t in tests), mean(t.shadow for t in tests)
        yield dict(family=family, regime=law, draw=draw, arm=arm, offered=offered, released=release, age=age,
                   threshold=threshold, rank_interactions=rank_interactions, fit_interactions=training.charged if training else 0,
                   screen_interactions=screening.charged if screening else 0, audit_interactions=evidence.charged if evidence else 0,
                   assessment_interactions=assessment.charged if assessment else 0,
                   audit_gain_lower=gain, audit_harm_upper=harm, audit_conditional_upper=conditional,
                   candidate_protected=protected, candidate_shadow=shadow, candidate_vetoes=vetoes,
                   candidate_marked=sum(t.loss for t in tests), candidate_exposed=sum(t.exposure for t in tests),
                   early_losses=early_losses, shadow_released=shadow if release else floor,
                   protected_released=protected if release else floor, sampled_harm=release and tests[0].loss,
                   sampled_exposure=release and tests[0].exposure)


def paired(family, rows):
    indexed = {(r["draw"], r["regime"], r["arm"]): r["shadow_released"] for r in rows}
    laws = design.regimes(family)
    draws = sorted({r["draw"] for r in rows})
    for control in ARMS[:2]:
        differences = [mean(indexed[draw, law, "prefix_gate"] - indexed[draw, law, control] for law in laws) for draw in draws]
        wins = sum(delta > 1e-12 for delta in differences)
        losses = sum(delta < -1e-12 for delta in differences)
        decided = wins + losses
        probability = sum(comb(decided, wins_at_least) for wins_at_least in range(wins, decided + 1)) / 2 ** decided
        gain = mean(differences)
        yield dict(family=family, control=control, draws=len(draws), mean_shadow_lift=gain, wins=wins, losses=losses,
                   p=probability, lift_gate=gain >= LIFT and probability <= LIFT_ERROR / (2 * len(design.WITNESSES)))


def study(family, directory, output):
    seal = design.lock()
    registered = {draw for draw in DRAWS if draw % STRIDE == OFFSET}
    identities = {(law, draw) for law in design.regimes(family) for draw in registered}
    seen, rows = set(), []
    for path in sorted(directory.rglob(f"{family}-*.jsonl.gz")):
        shard = int(path.name.removesuffix(".jsonl.gz").rsplit("-", 1)[1])
        if not 0 <= shard < design.SHARDS[family]:
            raise ValueError("the source shard falls outside the registered partition")
        assigned = set(DRAWS[shard::design.SHARDS[family]])
        if not assigned.intersection(registered):
            continue
        _, records = verified_shard(path, seal)
        for row in records:
            identity = row["regime"], row["draw"]
            if row["draw"] not in registered:
                continue
            if (row["family"] != family or row["draw"] not in assigned or identity not in identities
                    or identity in seen or row["learner"]["spent"] != TOTAL or row["learner"]["blocked"]):
                raise ValueError("the source archive contains an invalid or duplicate prefix-study draw")
            seen.add(identity)
            rows.extend(compare(row))
    if seen != identities:
        raise ValueError("the archive of registered prefix-study draws is incomplete")
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    cells = []
    for law in design.regimes(family):
        for arm in ARMS:
            group = [r for r in rows if (r["regime"], r["arm"]) == (law, arm)]
            cells.append(dict(family=family, regime=law, arm=arm, draws=len(group),
                              **{field: sum(r[field] for r in group) for field in ("offered", "released", "candidate_vetoes",
                                 "candidate_marked", "candidate_exposed", "early_losses", "sampled_harm", "sampled_exposure")},
                              **{field: mean(r[field] for r in group) for field in ("rank_interactions", "fit_interactions",
                                 "screen_interactions", "audit_interactions", "assessment_interactions", "candidate_protected",
                                 "candidate_shadow", "shadow_released", "protected_released")}))
    write_csv(output / "cells.csv", cells)
    write_csv(output / "paired.csv", list(paired(family, rows)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=design.WITNESSES, required=True)
    parser.add_argument("--input", type=Path, dest="directory", required=True)
    parser.add_argument("--output", type=Path, required=True)
    study(**vars(parser.parse_args()))
