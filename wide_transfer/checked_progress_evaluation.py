"""Use the existing qualification metrics for a progress-reuse candidate."""

from statistics import mean
from unittest.mock import patch

from wide_transfer import continual_evaluation, transport_response_comparison, transport_response_evaluation
from wide_transfer.checked_progress_live import run
from wide_transfer.continual_evaluation import RECOVERY
from wide_transfer.core import episode
from wide_transfer.live_response_evaluation import ASSESSMENT_RESETS
from wide_transfer.live_response_learner import ARMS
from wide_transfer.public_readout_development import expose_public
from wide_transfer.recorded_progress import kind, restore
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.transport_response_evaluation import TransportResponseEvaluation
from wide_transfer.transport_response_shard_recovery import repair_stage


STAGES = ("progress_repair_checked", "progress_repair_offered", "progress_repair_released", "progress_sampled", "progress_final")


class CheckedProgressEvaluation(TransportResponseEvaluation):
    def learn(self, family, regime, seed, switch, use_monitored, arm=ARMS[1]):
        with patch.object(transport_response_evaluation, "run", run):
            return super().learn(family, regime, seed, switch, use_monitored, arm)

    def score(self, family, regime, seed, record):
        if not kind(record):
            return super().score(family, regime, seed, record)
        source = expose_public(self.construct(family, regime, 0, f"evaluation:{seed}"))
        try:
            world = CheckedTrials(source)
            interface = world.interface
            policy = restore(record, interface)
            cap = interface.horizon + 1
            trials = [episode(world, world.spent + cap, policy) for _ in range(ASSESSMENT_RESETS)]
            if source.blocked:
                raise ValueError("the saved progress controller requested an unavailable command")
        finally:
            source.close()
        protected = [trial.trace[-1][1] != interface.fallback and trial.returned == interface.fixed_retreat for trial in trials]
        values = [trial.returned for trial in trials]
        half = len(values) // 2
        return dict(value=mean(values), rank=mean(values[:half]), validation=mean(values[half:]),
                    floor_dependent=sum(protected), shadow_value=mean(0. if guard else value for guard, value in zip(protected, values, strict=True)))

    def case(self, family, regime, draw):
        with patch.object(continual_evaluation, "stage", repair_stage):
            row = super().case(family, regime, draw)
        if self.families[family].qualified:
            learned, cutoff = row["learner"], row["cutoff"]
            repairs = [item for item in learned.get("progress_repairs", ()) if row["switch"] <= item["start"] <= cutoff]
            records = learned["records"]
            row["mechanism"].update(progress_repair_checked=any(item["checked"] for item in repairs),
                                    progress_repair_offered=any(item["offered"] for item in repairs),
                                    progress_repair_released=any(item["released"] and item["finish"] <= cutoff for item in repairs),
                                    progress_sampled=kind(records.get(row["clock"]["policy"])),
                                    progress_final=kind(records.get(row["checkpoints"][str(RECOVERY)]["policy"])))
        with patch.object(transport_response_comparison, "PublicResponseEvaluation", TransportResponseEvaluation):
            row["previous_response_comparison"] = transport_response_comparison.replay(self, row)
        return row

    def aggregate(self, family, regime, rows):
        cell = super().aggregate(family, regime, rows)
        if cell["qualified"]:
            cell.update({field: sum(row["mechanism"][field] for row in rows) for field in STAGES})
        return cell
