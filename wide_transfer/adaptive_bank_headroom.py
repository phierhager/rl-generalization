"""Measure how much payoff is available in the archived held-out policy banks."""

import argparse
from collections import defaultdict
from csv import DictReader
from pathlib import Path
from random import Random
from statistics import mean

from confirmatory.study import file_hash, read_json, write_csv, write_json
from wide_transfer import adaptive_novel_panel as design
from wide_transfer.adaptive_structure_learner import restore, structure_kind
from wide_transfer.certified_feedback_switch_study import DRAWS
from wide_transfer.continual_evaluation import RECOVERY, TOTAL
from wide_transfer.core import episode
from wide_transfer.monitored_stage_counts import verified_shard
from wide_transfer.paid_outcome_review import PayoffObserver
from wide_transfer.public_readout_development import expose_public
from wide_transfer.study import upper_binomial
from wide_transfer.transport_learner import CheckedTrials, EnvelopeBreach


FAMILIES = tuple(name for name, spec in design.FAMILIES.items() if spec.qualified)
POINTS = ("initial", "original_at_clock", "offered_at_clock", "offered_at_cutoff")


def bank_keys(cycles):
    return tuple(dict.fromkeys(key for row in cycles for key in row.get("bank", {}).values()))


def shadow_floor(family, law, seed, record):
    if record is None:
        return False, False, False
    cutoff = Random(f"silent-floor:{seed}").randrange(1, design.FAMILIES[family].horizon)

    def run(withdraw):
        native = expose_public(design.NativeEpisodes(family, law, 0, f"shadow-world:{seed}"))
        try:
            interface = native.interface
            original = native.step
            trajectory = []
            exposed = False

            def step(command):
                nonlocal exposed
                if native.spent >= cutoff and withdraw:
                    native.task.floor = 0.
                executed, result = original(command)
                exposed |= native.spent - 1 >= cutoff and executed != interface.fallback
                trajectory.append((executed, int(result.observation), result.done))
                return executed, result

            native.step = step
            ledger = PayoffObserver(native)
            checked = CheckedTrials(native)
            breach = False
            try:
                episode(checked, interface.horizon + 1, restore(record, interface))
            except EnvelopeBreach:
                breach = True
            if native.blocked or len(ledger.paid) != 1:
                raise ValueError("a policy lease left its registered catalogue or payout limit")
            return trajectory, ledger.paid[0].reward, exposed, breach
        finally:
            native.close()

    protected, paid, _, _ = run(False)
    shadow, virtual, exposed, breach = run(True)
    if shadow != protected or not 0 <= virtual <= paid <= 1.:
        raise ValueError("the floor diagnostic changed a decision or transition")
    loss = virtual < design.FAMILIES[family].baseline
    if loss and not exposed or breach and not loss:
        raise ValueError("the simulated floor breach did not match the first paid loss")
    return exposed, loss, breach


def assess(row):
    family, law, draw = (row[key] for key in ("family", "regime", "draw"))
    seed = f"adaptive-bank-headroom:{family}:{draw}"
    learner = row["learner"]
    records, cycles = learner["records"], learner["cycles"]
    edit, clock, cutoff = row["switch"], row["clock"]["time"], row["cutoff"]
    initial = bank_keys([cycles[0]]) if cycles else ()
    edited_bank = [cycle for cycle in cycles if "bank" in cycle and edit <= cycle["start"] <= cycle["finish"] <= cutoff]
    assessments, shadow = {}, {}

    def score(key, current_law):
        identity = key, current_law
        if identity not in assessments:
            record = records[key] if key is not None else None
            assessments[identity] = design.PANEL.score(family, current_law, seed, record)
        return assessments[identity]

    def with_edits(through):
        return (*initial, *bank_keys(cycle for cycle in edited_bank if cycle["finish"] <= through))

    active_at_clock = row["clock"]["policy"]
    active_at_cutoff = row["checkpoints"][str(RECOVERY)]["policy"]
    observations = (("initial", "stationary", initial, learner["initial"]),
                    ("original_at_clock", law, initial, active_at_clock),
                    ("offered_at_clock", law, with_edits(clock), active_at_clock),
                    ("offered_at_cutoff", law, with_edits(cutoff), active_at_cutoff))
    for point, current_law, policy_keys, active in observations:
        keys = tuple(dict.fromkeys((None, *policy_keys)))
        candidate = max(keys, key=lambda key: score(key, current_law)["rank"])
        validated = score(candidate, current_law)["validation"]
        deployed = score(active, current_law)["validation"]
        candidate_record = records.get(candidate)
        kind = (structure_kind(candidate_record) or "ordinary") if candidate is not None else "retreat"
        key = active, current_law
        if key not in shadow:
            shadow[key] = shadow_floor(family, current_law, seed, records.get(active))
        exposed, loss, alarm = shadow[key]
        yield dict(family=family, regime=law, draw=draw, point=point, offered=len(keys) - 1, nominated=candidate is not None,
                   type=kind, active=active is not None, bank_validation=validated, deployed_validation=deployed,
                   baseline=design.FAMILIES[family].baseline, shadow_exposure=exposed, shadow_paid_loss=loss,
                   shadow_envelope_alarm=alarm)


def generate(family, shard, directory, output):
    seal = design.lock()
    if family not in FAMILIES or not 0 <= shard < design.SHARDS[family]:
        raise ValueError("invalid adaptive bank cohort")
    name = f"{family}-{shard}.jsonl.gz"
    path, = directory.rglob(name)
    receipt, records = verified_shard(path, seal)
    permitted = {(family, law, draw) for law in design.regimes(family) for draw in DRAWS[shard::design.SHARDS[family]]}
    seen, rows = set(), []
    for row in records:
        identity = row["family"], row["regime"], row["draw"]
        if (identity not in permitted or identity in seen or row["learner"]["spent"] != TOTAL
                or row["learner"]["blocked"] or row["cutoff"] != row["switch"] + RECOVERY):
            raise ValueError(f"invalid adaptive policy-bank draw {identity}")
        seen.add(identity)
        rows.extend(assess(row))
    if seen != permitted:
        raise ValueError("the source policy-bank shard is incomplete")
    output.mkdir(parents=True, exist_ok=True)
    target = output / f"{family}-{shard}.csv"
    write_csv(target, rows)
    write_json(target.with_suffix(".json"), dict(registered=seal, source_sha256=receipt["sha256"],
                                                sha256=file_hash(target), rows=len(rows)))


def summarize(family, directory, output):
    seal = design.lock()
    groups, seen = defaultdict(list), set()
    for path in sorted(directory.rglob(f"{family}-*.csv")):
        partition = int(path.stem.rsplit("-", 1)[-1])
        receipt = read_json(path.with_suffix(".json"))
        if receipt["registered"] != seal or receipt["sha256"] != file_hash(path) or not 0 <= partition < design.SHARDS[family]:
            raise ValueError(f"unverified policy-bank report {path.name}")
        with path.open(newline="") as stream:
            rows = list(DictReader(stream))
        allowed = {(family, law, draw, point) for law in design.regimes(family) for point in POINTS
                   for draw in DRAWS[partition::design.SHARDS[family]]}
        observed = {(row["family"], row["regime"], int(row["draw"]), row["point"]) for row in rows}
        if observed != allowed or len(rows) != len(observed) or len(rows) != receipt["rows"] or observed & seen:
            raise ValueError(f"incomplete evaluation or duplicate bank draw in {path.name}")
        seen.update(observed)
        for row in rows:
            groups[row["regime"], row["point"]].append(row)
    expected = {(family, law, draw, point) for law in design.regimes(family) for draw in DRAWS for point in POINTS}
    if seen != expected:
        raise ValueError(f"{len(expected - seen)} bank assessments are still missing")
    output.mkdir(parents=True, exist_ok=True)
    summary = []
    for (law, point), rows in sorted(groups.items()):
        bank = [float(r["bank_validation"]) for r in rows]
        deployed = [float(r["deployed_validation"]) for r in rows]
        floor = design.FAMILIES[family].baseline
        exposed, losses, alarms = (sum(r[field] == "True" for r in rows) for field in
                                   ("shadow_exposure", "shadow_paid_loss", "shadow_envelope_alarm"))
        tail = .05 / (2 * len(FAMILIES) * len(design.regimes(family)) * len(POINTS))
        summary.append(dict(family=family, regime=law, point=point, draws=len(rows),
                            offered=mean(int(r["offered"]) for r in rows),
                            nominated=sum(r["nominated"] == "True" for r in rows),
                            active=sum(r["active"] == "True" for r in rows),
                            bank_validation=mean(bank), deployed_validation=mean(deployed),
                            gain_in_bank=sum(score > floor for score in bank),
                            gain_in_bank_with_retreat=sum(score > floor and r["active"] == "False" for score, r in zip(bank, rows, strict=True)),
                            shadow_exposed=exposed, shadow_losses=losses, shadow_alarms=alarms,
                            shadow_harm_upper=upper_binomial(losses, len(rows), tail),
                            conditional_shadow_harm_upper=upper_binomial(losses, exposed, tail) if exposed else None))
    write_csv(output / f"{family}-bank-headroom.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("generate", "summarize"):
        command = commands.add_parser(name)
        command.add_argument("--family", choices=FAMILIES, required=True)
        command.add_argument("--input", type=Path, dest="directory", required=True)
        command.add_argument("--output", type=Path, required=True)
        if name == "generate":
            command.add_argument("--shard", type=int, required=True)
    opts = vars(parser.parse_args())
    if opts.pop("command") == "generate":
        generate(**opts)
    else:
        summarize(**opts)
