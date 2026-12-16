"""Test whether independently checked motion can compose a coverage policy."""

import argparse
from itertools import product
from pathlib import Path
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from online_study.learning import Controller, Representation
from wide_transfer.conjunctive_exploration_development import FAMILIES, SHARED, Routed, early_exit, learn_rules
from wide_transfer.core import episode
from wide_transfer.envelope_audit_development import normalized_audit
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.learned_readout_memory_development import DESIGNS, native, raw
from wide_transfer.paid_outcome_review import PayoffObserver
from wide_transfer.public_readout_development import PublicVector
from wide_transfer.raster_effects import UNIT, choose_raster
from wide_transfer.readout_policy_transfer_development import AUDIT, RESETS
from wide_transfer.structured_decisions import build_bank, screen
from wide_transfer.temporal_portfolio_learner import restore
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.typed_portfolio import PortfolioFit


REGIMES = ("stationary", "dynamics", "objective", "observation", "actions")
ARMS = ("ordinary", "viable_motion", "component_motion")
DRAWS = range(1060600, 1060608)
SHARDS = 4
SMOKE = 1060660


def examples(trials, floor):
    data = []
    for index, trial in enumerate(trials):
        before = trial.observation
        for remaining, command, outcome in trial.trace:
            if remaining > 2 and isinstance(outcome.observation, PublicVector):
                data.append((raw(before), raw(outcome.observation), command,
                             not early_exit(remaining, outcome, floor), index % 3))
            before = outcome.observation
    return tuple(np.asarray(part) for part in zip(*data, strict=True))


def cover(open_cells, start):
    seen = {start}
    path = []
    height, width = open_cells.shape

    def visit(point):
        for dr, dc in UNIT:
            row, col = following = (point[0] + dr, point[1] + dc)
            if 0 <= row < height and 0 <= col < width and open_cells[row, col] and following not in seen:
                seen.add(following)
                path.append((dr, dc))
                visit(following)
                path.append((-dr, -dc))

    visit(start)
    return path if len(seen) == np.count_nonzero(open_cells) else []


class Coverage:
    representation = Representation()

    def __init__(self, raster, interface):
        self.raster, self.horizon, self.fallback = raster, interface.horizon, interface.fallback
        self.table, self.guards = {}, {}
        self.route, self.expected = [], None
        self.commands = None if raster is None else np.asarray([motion for _, motion in raster.commands])

    def action(self, context, remaining, abort=False):
        if abort or self.raster is None:
            return self.fallback
        frame = raw(context[0])
        observed = frame[list(self.raster.axes)]
        if not np.equal(observed, np.round(observed)).all():
            return self.fallback
        open_cells = self.raster.cells(frame)
        positions = self.raster.positions(frame).reshape(-1, 2)
        lead = tuple(positions[0])
        if remaining == self.horizon:
            shape = open_cells.reshape(self.raster.shape)
            if not self.raster.permits(open_cells, positions).all():
                return self.fallback
            self.route = cover(shape, lead)
            self.expected = lead
        if not self.route or lead != self.expected:
            return self.fallback
        motion = self.route.pop(0)
        targets = self.commands + positions[None, :, :]
        layout = np.broadcast_to(open_cells, (len(targets), open_cells.size))
        legal = self.raster.permits(layout, targets).all(axis=1)
        parallel = np.equal(self.commands[:, 0], motion).all(axis=1)
        matches = np.flatnonzero(legal & parallel)
        if not len(matches):
            return self.fallback
        option = int(matches[0])
        self.expected = tuple(targets[option, 0])
        return self.raster.commands[option][0]


def score_policy(family, regime, seed, make_policy):
    audit = native(family, regime, f"checking:{seed}")
    observe = PayoffObserver(audit)
    try:
        reference = Controller(Representation(), audit.interface.fallback)
        policy = make_policy(audit.interface)
        proof = normalized_audit(audit, policy, reference, AUDIT, 1, 0.)
        spent = audit.spent
        if audit.blocked or spent > AUDIT:
            raise ValueError("the inferred coverage policy exceeded its protected budget")
    finally:
        audit.close()
    scored = native(family, regime, f"assessment:{seed}")
    try:
        checked = CheckedTrials(scored)
        policy = make_policy(scored.interface)
        values = [episode(checked, checked.spent + checked.interface.horizon + 1, policy).returned for _ in range(RESETS)]
        if scored.blocked:
            raise ValueError("the inferred coverage policy left the protected catalogue")
    finally:
        scored.close()
    approved = proof["bound"] > 0
    value = mean(values)
    return dict(approved=approved, audit=spent, value=value, released=value if approved else observe.floor,
                paid_loss=any(outcome.reward < observe.floor for outcome in observe.paid))


def case(family, regime, draw):
    seed = f"raster-effects:{family}:{draw}"
    training = native(family, regime, f"training:{seed}")
    observe = PayoffObserver(training)
    try:
        checked = CheckedTrials(training)
        actions = tuple(action for action in training.interface.protected if action != training.interface.fallback)
        fit = PortfolioFit(checked.interface, f"fit:{seed}", observe.floor)
        fit.advance(checked, SHARED, SHARED)
        rules = learn_rules(fit.trials, actions, observe.floor)
        fit.advance(Routed(checked, rules, actions, "conjunctions", seed), BUDGET.fit, BUDGET.fit - SHARED)
        bank = build_bank(fit)
        transitions = examples(fit.trials, observe.floor)
        layouts = {arm: choose_raster(*transitions, use_terminal=arm == "component_motion") for arm in ARMS[1:]}
        if training.blocked or checked.spent != BUDGET.fit:
            raise ValueError("the common motion evidence exceeded the protected catalogue or budget")
    finally:
        training.close()
    selection = native(family, regime, f"screen:{seed}")
    try:
        chosen, _ = screen(CheckedTrials(selection), bank, BUDGET.screen, BUDGET)
        if selection.blocked:
            raise ValueError("the common screen left the protected catalogue")
    finally:
        selection.close()
    record = bank[chosen].record()
    for arm in ARMS:
        layout = layouts.get(arm)
        if arm in layouts:
            result = score_policy(family, regime, seed, lambda interface: DeadlineController(Coverage(layout, interface)))
        else:
            result = score_policy(family, regime, seed, lambda interface: restore(record, interface.horizon))
        result["paid_loss"] |= any(r.reward < observe.floor for r in observe.paid)
        yield dict(family=family, regime=regime, draw=draw, arm=arm, layout=layout is not None,
                   agents=len(layout.axes) // 2 if layout else 0, supported_commands=len(layout.commands) if layout else 0,
                   shape="x".join(map(str, layout.shape)) if layout else "", **result)


def study(family, shard, output, smoke):
    DESIGNS[family].lock()
    draws = (SMOKE,) if smoke else DRAWS[shard::SHARDS]
    regimes = ("stationary",) if smoke else REGIMES
    rows = [row for draw, regime in product(draws, regimes) for row in case(family, regime, draw)]
    cells = []
    for regime, arm in product(regimes, ARMS):
        group = [row for row in rows if row["regime"] == regime and row["arm"] == arm]
        cells.append(dict(family=family, regime=regime, arm=arm, draws=len(group),
                          **{key: sum(row[key] for row in group) for key in ("approved", "paid_loss", "layout")},
                          **{key: mean(row[key] for row in group) for key in
                             ("audit", "value", "released", "agents", "supported_commands")}))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    write_csv(output / "raster-effects.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", required=True, choices=FAMILIES)
    parser.add_argument("--shard", type=int, choices=range(SHARDS), default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    study(**vars(parser.parse_args()))
