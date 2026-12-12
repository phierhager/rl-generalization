"""Measure monitored response reuse with the existing qualification protocol."""

from wide_transfer.continual_evaluation import EARLY, RECOVERY, TOTAL
from wide_transfer.live_response_learner import ARMS
from wide_transfer.paid_outcome_review import PayoffObserver
from wide_transfer.public_response_evaluation import PublicResponseEvaluation
from wide_transfer.response_live_development import CALIBRATION
from wide_transfer.transport_response_learner import run


STAGES = ("response_transport_attempted", "response_transport_renewed", "response_transport_certified",
          "response_transport_sampled", "response_transport_final", "response_alarm_ready", "response_alarm_ready_before_edit",
          "response_alarm_early")


class TransportResponseEvaluation(PublicResponseEvaluation):
    def learn(self, family, regime, seed, switch, use_monitored, arm=ARMS[1]):
        if not use_monitored:
            return super().learn(family, regime, seed, switch, False, arm)
        source = self.construct(family, regime, switch, f"training:{seed}")
        try:
            ledger = PayoffObserver(source)
            execute, commands = source.step, 0

            def counted(command):
                nonlocal commands
                executed, result = execute(command)
                commands += executed != source.interface.fallback
                return executed, result

            source.step = counted
            learned = run(source, f"learner:{seed}", self.enforced_floor(family, regime), arm)
            if learned["spent"] != TOTAL or learned["blocked"]:
                raise ValueError("the response transport learner exceeded its command or interaction budget")
            first = min((ticket["start"] for ticket in learned["tickets"] if ticket["end"] > ticket["start"]), default=None)
            losses = [item for item in ledger.paid if item.reward < ledger.floor]
            learned["paid"] = dict(loss=bool(losses), before_release=any(first is None or item.end <= first for item in losses),
                                   task_commands=commands, task_episodes=sum(item.used_task_action for item in ledger.paid),
                                   unfinished=ledger.incomplete + ledger.active)
            return learned, source.mixed_start
        finally:
            source.close()

    def case(self, family, regime, draw):
        row = super().case(family, regime, draw)
        if not self.families[family].qualified:
            return row
        learned, edit, cutoff = row["learner"], row["switch"], row["cutoff"]
        attempts = [cycle for cycle in learned["cycles"] if cycle.get("response_transport") and edit <= cycle["start"]
                    and cycle["finish"] <= cutoff]
        qualified = [cycle for cycle in attempts if cycle["proof"]["bound"] > 0]
        updates = {cycle["policy"] for cycle in qualified if cycle["selected"] in ("transport_commands", "transport_dynamics")}
        monitors = learned.get("response_monitors", ())
        row["mechanism"].update(response_transport_attempted=bool(attempts), response_transport_certified=bool(updates),
                                response_transport_renewed=any(cycle["selected"] == "checked_incumbent" for cycle in qualified),
                                response_transport_sampled=row["clock"]["policy"] in updates,
                                response_transport_final=row["checkpoints"][str(RECOVERY)]["policy"] in updates,
                                response_alarm_ready=any(item["calibration"] == CALIBRATION for item in monitors),
                                response_alarm_ready_before_edit=any(item["ready"] is not None and item["ready"] <= edit
                                                                     for item in monitors),
                                response_alarm_early=any(item["signal"] is not None and edit < item["signal"] <= edit + EARLY
                                                         for item in monitors))
        return row

    def aggregate(self, family, regime, rows):
        cell = super().aggregate(family, regime, rows)
        if cell["qualified"]:
            cell.update({stage: sum(row["mechanism"][stage] for row in rows) for stage in STAGES})
        return cell
