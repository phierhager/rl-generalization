"""Use both registered recovery clocks after an independently timed second edit."""

from random import Random
from statistics import mean

from wide_transfer.adaptive_structure_evaluation import AdaptiveStructureEvaluation
from wide_transfer.adaptive_structure_learner import structure_kind
from wide_transfer.continual_evaluation import EARLY, RECOVERY, TOTAL
from wide_transfer.live_response_mechanisms import ALARMS
from wide_transfer.oracle_bracket import compare as oracle_compare
from wide_transfer.study import ALPHA_GAIN, ALPHA_HARM, ticket_at, upper_binomial


FIRST_CHANGE = (16417, 17407)
CHANGE_SEPARATION = (2048, 3072)
SEQUENCES = {
    "stationary": ("stationary", "stationary"),
    "mask_then_remap": ("observation", "actions"),
    "dynamics_then_goal": ("dynamics", "objective"),
    "goal_then_mask": ("objective", "observation"),
}


def chronological(make, family, first_law, second_law, first, second, seed):
    source = make(family, first_law, first, seed)

    def with_second(operation):
        def called(*arguments):
            if source.spent >= second:
                source.regime, source.switch = second_law, second
            return operation(*arguments)

        return called

    source.reset = with_second(source.reset)
    source.step = with_second(source.step)
    return source


def schedule(family, draw, namespace):
    seed = f"{namespace}:{family}:{draw}"
    first = Random(f"first-edit:{seed}").randint(*FIRST_CHANGE)
    second = first + Random(f"second-edit:{seed}").randint(*CHANGE_SEPARATION)
    cutoff = second + RECOVERY
    if cutoff >= TOTAL or second <= first + EARLY:
        raise ValueError("the registered edits do not leave both recovery windows")
    at_first = Random(f"first-clock:{seed}").randint(first + EARLY, second - 1)
    at_second = Random(f"second-clock:{seed}").randint(second + EARLY, cutoff)
    return seed, first, second, cutoff, at_first, at_second


def evaluate(design, family, sequence, draw, namespace):
    seed, first, second, cutoff, at_first, at_second = schedule(family, draw, namespace)
    first_law, second_law = SEQUENCES[sequence]

    def construct(task, law, switch, identity):
        if switch:
            return chronological(design.NativeEpisodes, task, first_law, second_law, switch, second, identity)
        return design.NativeEpisodes(task, law, 0, identity)

    panel = AdaptiveStructureEvaluation(namespace, design.FAMILIES, construct, design.regimes, design.oracle_bracket,
                                        design.enforced_floor)
    learned, _ = panel.learn(family, first_law, seed, first, True)
    keys = learned["records"]
    tickets = learned["tickets"]

    def value(at, law):
        key = ticket_at(tickets, at)
        record = keys.get(key)
        scored = panel.score(family, law, seed, record)
        return scored["value"], structure_kind(record), key is not None, scored.get("shadow_value")

    pre_second, previous_kind, first_active, _ = value(at_first, first_law)
    sampled, sampled_kind, sampled_active, sampled_shadow = value(at_second, second_law)
    final, final_kind, final_active, final_shadow = value(cutoff, second_law)
    floor = design.FAMILIES[family].baseline
    feasible, maximum = design.oracle_bracket(family, second_law, f"evaluation:{seed}")
    if not floor <= feasible <= maximum <= 1:
        raise ValueError("the repeated-edit comparator returned an invalid bracket")
    exposure = [ticket for ticket in tickets if ticket["start"] < min(ticket["end"], cutoff)]
    envelope = any(a["stage"] == "envelope" and a["time"] <= cutoff for a in learned["alarms"])
    risk = bool(exposure and (envelope or any("deadline" not in keys[ticket["policy"]] for ticket in exposure)))

    def phase(start, stop):
        alarms = [event["time"] for event in learned["alarms"] if start <= event["time"] < stop and event["stage"] in ALARMS]
        alarm = min(alarms, default=None)
        cycles = [c for c in learned["cycles"] if start <= c["start"] <= c["finish"] < stop and "bank" in c]
        repairs = [c for c in cycles if alarm is not None and c["start"] >= alarm]
        first_repair = min((c["start"] for c in repairs), default=None)
        proof = min((c["finish"] for c in cycles if c["proof"]["bound"] > 0), default=None)
        repair_proof = min((c["finish"] for c in repairs if c["proof"]["bound"] > 0), default=None)
        return dict(alarm=alarm, repair=first_repair, proof=proof, repair_proof=repair_proof)

    return dict(family=family, sequence=sequence, draw=draw, first=first, second=second, cutoff=cutoff,
                first_sample=at_first, second_sample=at_second, first_value=pre_second, sampled=sampled, final=final,
                first_kind=previous_kind, sampled_kind=sampled_kind, final_kind=final_kind,
                first_phase=phase(first, second), second_phase=phase(second, cutoff + 1),
                initialization=bool(learned["initial"]), first_active=first_active, sampled_active=sampled_active,
                final_active=final_active, sampled_shadow=sampled_shadow, final_shadow=final_shadow,
                active_first=ticket_at(tickets, first - 1) is not None, active_second=ticket_at(tickets, second - 1) is not None,
                paid_loss=learned["paid"]["loss"], exposed=bool(exposure), potential_harm=risk,
                feasible=feasible, maximum=maximum, baseline=floor, spent=learned["spent"], blocked=learned["blocked"])


def aggregate(rows, conditions):
    if not rows or any(row["spent"] != TOTAL or row["blocked"] for row in rows):
        raise ValueError("repeated-edit aggregation requires a complete protected cohort")
    family, sequence, floor = rows[0]["family"], rows[0]["sequence"], rows[0]["baseline"]
    if any((r["family"], r["sequence"], r["baseline"]) != (family, sequence, floor) for r in rows):
        raise ValueError("an assessment cell combined different families or edit sequences")
    harm, paid, exposed = (sum(row[field] for row in rows) for field in ("potential_harm", "paid_loss", "exposed"))
    alpha = ALPHA_HARM / (3 * conditions)
    bounds = (upper_binomial(harm, len(rows), alpha), upper_binomial(harm, exposed, alpha),
              upper_binomial(paid, len(rows), alpha))
    cell = dict(family=family, sequence=sequence, draws=len(rows), potential_harm=harm, paid_loss=paid, exposed=exposed,
                harm_upper=bounds[0], conditional_harm_upper=bounds[1], paid_harm_upper=bounds[2],
                harm_pass=all(bound is not None and bound <= .05 for bound in bounds))
    for field in ("initialization", "active_first", "first_active", "active_second", "sampled_active", "final_active"):
        cell[field] = sum(row[field] for row in rows)
    for label in ("first", "second"):
        for event in ("alarm", "repair", "proof", "repair_proof"):
            times = [row[f"{label}_phase"][event] - row[label] for row in rows if row[f"{label}_phase"][event] is not None]
            cell[f"{label}_{event}"] = len(times)
            cell[f"{label}_{event}_average_delay"] = mean(times) if times else None
    cell["both_repaired_and_recertified"] = sum(r["first_phase"]["repair_proof"] is not None and
                                               r["second_phase"]["repair_proof"] is not None for r in rows)
    feasible, upper = ([r[key] for r in rows] for key in ("feasible", "maximum"))
    for point in ("sampled", "final"):
        values = [r[point] for r in rows]
        cell[f"{point}_value"] = mean(values)
        cell[f"{point}_gain_fraction"] = (mean(values) - floor) / (mean(upper) - floor)
        shadow = [row[f"{point}_shadow"] for row in rows if row[f"{point}_shadow"] is not None]
        cell[f"{point}_shadow_value"] = mean(shadow) if shadow else None
        for target in (80, 90):
            interval = oracle_compare(values, feasible, upper, floor, target / 100, ALPHA_GAIN / (12 * conditions))
            cell.update({f"{point}_pass_{target}": interval.certified,
                         f"{point}_shortfall_{target}": interval.shortfall,
                         f"{point}_margin_lower_{target}": interval.target_margin_lower})
    return cell
