"""Replay two policy shortlists at an observed alarm without using the edit as a trigger."""

import argparse
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from online_study.learning import Controller, Representation
from wide_transfer.bank_headroom_study import PANELS, sealed_draws
from wide_transfer.continual_evaluation import RECOVERY, TOTAL
from wide_transfer.core import episode, select
from wide_transfer.envelope_audit_development import normalized_audit
from wide_transfer.envelope_learner import DeadlineController, lease, refresh
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.panel import FALLBACK, REGIMES
from wide_transfer.policy_recertification_development import ARMS, RESETS, shortlist
from wide_transfer.replanning_fit import restore
from wide_transfer.transport_learner import CheckedTrials


OFFSETS = (7, 15, 23, 31)
MONITOR_ALARMS = {"guard", "distribution", "response_frequency", "return"}


def retain_certification(environment, candidate, proof, cutoff):
    attempt = 1
    while environment.spent < cutoff:
        final_lease = environment.spent + BUDGET.lease >= cutoff
        returns, alarm = lease(environment, candidate, cutoff, BUDGET, proof)
        if alarm is not None:
            return False, alarm["stage"]
        if final_lease:
            return True, None
        attempt += 1
        proof = refresh(returns, proof, attempt)
        if proof is None:
            return False, "expired"
    return True, None


def case(family, row):
    panel = PANELS[family].PANEL
    mode, draw, switch, cutoff = (row[field] for field in ("regime", "draw", "switch", "cutoff"))
    horizon, floor = panel.families[family].horizon, panel.families[family].baseline
    original = row["checkpoints"][str(RECOVERY)]["value"]
    original_live = row["checkpoints"][str(RECOVERY)]["policy"] is not None
    learner = row["learner"]
    alarm = next((event["time"] for event in learner["alarms"]
                  if event["stage"] in MONITOR_ALARMS and BUDGET.initial <= event["time"] <= cutoff), None)
    fork = None if alarm is None else alarm + RECOVERY // 2

    if fork is None or fork + horizon + 1 > cutoff:
        for arm in ARMS:
            yield dict(family=family, regime=mode, draw=draw, arm=arm, alarm=alarm, fork=fork, tried=False,
                       alarm_before_edit=alarm is not None and alarm < switch, differs=False, finished=None, retried_after_edit=False,
                       historical_selected=False, historical_certified=False, approved=False, active=original_live,
                       audit_crossed=False, revoked=None, released=original, original=original)
        return

    def source(stage, clock, pure=False):
        seed = f"alarm-recertification-{stage}:{panel.namespace}:{family}:{draw}"
        environment = panel.construct(family, mode, 0 if pure else switch, seed)
        environment.spent = clock
        return environment

    records = learner["records"]
    reference = DeadlineController(Controller(Representation(), FALLBACK))
    recent, historical = shortlist(learner, alarm, fork)
    for arm, bank in zip(ARMS, (recent, historical), strict=True):
        policies = {slot: reference if key is None else restore(records[key], horizon) for slot, key in enumerate(bank)}
        screening = source("screening", fork)
        try:
            selected, _ = select(CheckedTrials(screening), policies, min(TOTAL, fork + BUDGET.screen))
            audit_clock = screening.spent
            if screening.blocked:
                raise ValueError("alarm replay screening exceeded its protected interface")
        finally:
            screening.close()
        candidate = policies[selected]
        audited = source("audit", audit_clock)
        try:
            proof = normalized_audit(audited, candidate, reference, min(TOTAL, audit_clock + BUDGET.renew), 1, 0.0)
            finish = audited.spent
            approved = proof["bound"] > 0 and finish < cutoff
            if audited.blocked:
                raise ValueError("alarm replay audit used a prohibited action")
        finally:
            audited.close()
        active, revoked = False, None
        if approved:
            monitoring = source("monitor", finish)
            try:
                active, revoked = retain_certification(monitoring, candidate, proof, cutoff)
                if monitoring.blocked:
                    raise ValueError("alarm replay lease exceeded its protected interface")
            finally:
                monitoring.close()
        released = floor
        if active:
            evaluation = source("assessment", 0, pure=True)
            try:
                world = CheckedTrials(evaluation)
                released = mean(episode(world, world.spent + horizon + 1, candidate).returned for _ in range(RESETS))
            finally:
                evaluation.close()
        archived = arm == "historical_slot" and selected == len(bank) - 1 and bank != recent
        yield dict(family=family, regime=mode, draw=draw, arm=arm, alarm=alarm, fork=fork, tried=True,
                   alarm_before_edit=alarm < switch, differs=historical != recent, finished=finish, retried_after_edit=audit_clock >= switch,
                   historical_selected=archived, historical_certified=archived and approved, approved=approved, active=active,
                   audit_crossed=audit_clock < switch <= finish, revoked=revoked, released=released, original=original)


def study(family, directory, output):
    rows = [row for draw in sealed_draws(family, directory, OFFSETS) if draw["regime"] != "stationary"
            for row in case(family, draw)]
    rows.sort(key=lambda row: (REGIMES.index(row["regime"]), row["draw"], ARMS.index(row["arm"])))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    cells = []
    for regime in REGIMES[1:]:
        for arm in ARMS:
            group = [row for row in rows if (row["regime"], row["arm"]) == (regime, arm)]
            cells.append(dict(family=family, regime=regime, arm=arm, draws=len(group),
                              alarms=sum(row["alarm"] is not None for row in group),
                              **{field: sum(row[field] for row in group) for field in
                                 ("alarm_before_edit", "tried", "differs", "historical_selected", "historical_certified",
                                  "retried_after_edit", "audit_crossed", "approved", "active")},
                              **{field: mean(row[field] for row in group) for field in ("released", "original")}))
    write_csv(output / "alarm-recertification.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=PANELS, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    study(args.family, args.input, args.output)
