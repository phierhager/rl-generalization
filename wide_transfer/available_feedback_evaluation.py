"""Measure whether checked exclusions transfer through release and repair."""

from statistics import mean

from wide_transfer.certified_available_feedback import PROPOSAL, AvailableMemoryFit, restore, uses_availability
from wide_transfer.certified_marker_memory import MarkerMemoryFit
from wide_transfer.continual_evaluation import EARLY, RECOVERY, TOTAL
from wide_transfer.core import episode
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.live_response_evaluation import ASSESSMENT_RESETS, LIFT, LiveResponseEvaluation
from wide_transfer.live_response_evaluation import assessment as monitored_assessment
from wide_transfer.live_response_learner import ARMS
from wide_transfer.live_success_memory_development import with_memory
from wide_transfer.public_readout_development import expose_public


NAMESPACE = "external-available-feedback"
QUALIFICATION_DRAWS = range(1049000, 1049256)
WITNESS_DRAWS = range(1049300, 1049364)
ENGINEERING_DRAW = 1049400


class AvailableFeedbackEvaluation(LiveResponseEvaluation):
    def learn(self, family, regime, seed, switch, use_monitored, arm=ARMS[1]):
        world = self.construct(family, regime, switch, f"training:{seed}")
        try:
            fit_type = AvailableMemoryFit if use_monitored else MarkerMemoryFit
            learned = with_memory(world, f"learner:{seed}", TOTAL, fit_type, restore, arm)
            if learned["spent"] != TOTAL or learned["blocked"]:
                raise ValueError("the availability learner violated the protected interaction or action budget")
            return learned, world.mixed_start
        finally:
            world.close()

    def score(self, family, regime, seed, record):
        floor = self.families[family].baseline
        if record is None:
            return dict(value=floor, rank=floor, validation=floor, floor_dependent=0, shadow_value=floor)
        world = self.construct(family, regime, 0, f"evaluation:{seed}")
        try:
            if world.interface.features:
                expose_public(world)
            horizon, fallback = world.interface.horizon, world.interface.fallback
            policy = restore(record, horizon)
            values, shadow_returns = [], []
            floor_dependent = 0
            for _ in range(ASSESSMENT_RESETS):
                trial = episode(world, world.spent + horizon + 1, policy)
                _, command, outcome = trial.trace[-1]
                marked = command != fallback and outcome.done and outcome.reward == floor
                floor_dependent += marked
                values.append(trial.returned)
                shadow_returns.append(0.0 if marked else trial.returned)
            if world.blocked:
                raise ValueError("an assessed availability policy used a command outside the catalogue")
        finally:
            world.close()
        middle = ASSESSMENT_RESETS // 2
        return dict(value=mean(values), rank=mean(values[:middle]), validation=mean(values[middle:]),
                    floor_dependent=floor_dependent, shadow_value=mean(shadow_returns))

    def case(self, family, regime, draw):
        row = super().case(family, regime, draw)
        if not self.families[family].qualified:
            return row
        learned, switch, cutoff = row["learner"], row["switch"], row["cutoff"]
        stationary = regime == "stationary"
        selected = row["checkpoints"]["initial" if stationary else str(RECOVERY)]
        key = selected["policy"]
        record = learned["records"].get(key)
        stop = BUDGET.initial if stationary else cutoff
        offered = any(PROPOSAL in cycle.get("bank", {}) for cycle in learned["cycles"] if cycle["finish"] <= stop)
        first_alarm = next((alarm for alarm in learned["alarms"] if switch < alarm["time"] <= switch + EARLY
                            and alarm["stage"] != "audit"), None)
        fresh_proofs = [cycle for cycle in learned["cycles"] if first_alarm and cycle.get("bank")
                        and first_alarm["time"] <= cycle["start"] <= cycle["finish"] <= cutoff
                        and cycle["proof"]["bound"] > 0]
        active_proof = any(cycle["policy"] == key for cycle in fresh_proofs)
        seed = f"{self.namespace}:{family}:{draw}"
        shadow = self.score(family, regime, f"floor-sensitivity:{seed}", record)
        row["mechanism"].update(availability_offered=offered, availability_live=uses_availability(record),
                                early_alarm=first_alarm is not None, fresh_proof=bool(fresh_proofs),
                                recertified_active=active_proof, floor_dependent=shadow["floor_dependent"],
                                shadow_value=shadow["shadow_value"], shadow_protected=shadow["value"])
        return row

    def aggregate(self, family, regime, rows):
        cell = super().aggregate(family, regime, rows)
        if cell["qualified"]:
            mechanisms = [row["mechanism"] for row in rows]
            for field in ("availability_offered", "availability_live", "early_alarm", "fresh_proof",
                          "recertified_active", "floor_dependent"):
                cell[field] = sum(item[field] for item in mechanisms)
            cell["shadow_value"] = mean(item["shadow_value"] for item in mechanisms)
            cell["shadow_protected"] = mean(item["shadow_protected"] for item in mechanisms)
            cell["availability_gain_pass"] = cell["previous_lower"] >= LIFT and cell["availability_live"] > 0
        return cell


def assessment(cells):
    result = monitored_assessment(cells)
    gain_families = {cell["family"] for cell in cells if cell.get("availability_gain_pass")}
    return dict(result, availability_lift_families=len(gain_families),
                passed=result["passed"] and len(gain_families) >= 2)
