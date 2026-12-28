"""Guard a completion controller using the observable support of its model."""

from wide_transfer.completion_belief import CompletionBelief, CompletionBeliefPolicy
from wide_transfer.completion_structure import CompletionModel
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.public_readout_development import PublicVector


class ExpectedCompletion:
    def __init__(self, representation, belief, visible, action, floor):
        self.representation = representation
        self.belief = belief
        self.visible = visible
        self.action = action
        self.floor = floor

    def __eq__(self, signature):
        observation, payout, _ = signature
        if self.action not in self.representation.commands or not isinstance(observation, PublicVector):
            return False
        reading = self.representation.observed(observation)
        if reading[0] != self.visible:
            return False
        command = self.representation.commands[self.action]
        probability, _ = self.representation.probability(self.belief, command, reading, payout > 0, payout > self.floor)
        if not probability and self.floor == 0 and payout == 0:
            probability, _ = self.representation.probability(self.belief, command, reading, True)
        return probability > 0

    def __getitem__(self, _key):
        return None


class GuardedCompletion(CompletionBeliefPolicy):
    def __init__(self, model, actions, starts, floor, fallback, visible):
        super().__init__(CompletionBelief(model, actions, starts), actions, fallback, True)
        self.starts = tuple(sorted(starts.items()))
        self.floor, self.visible = floor, visible

    def action(self, context, remaining, abort=False):
        self.guards.clear()
        if abort or remaining <= 1:
            return self.fallback
        belief, visible = context
        if visible != self.visible or not belief:
            action = self.fallback
        else:
            action = super().action(context, remaining)
        if action != self.fallback or visible != self.visible or not belief:
            self.guards[context, action] = ExpectedCompletion(self.representation, belief, self.visible, action, self.floor)
        return action

    def record(self):
        model = self.representation.model
        data = dict(atoms=tuple(map(int, model.atoms)), groups=model.groups, turn=model.action_turn,
                    completion_weight=model.completion_weight, rewards=model.rewards, commands=self.actions,
                    starts=self.starts, visible=self.visible, floor=self.floor)
        return dict(completion_feedback=data, fallback=self.fallback, rows=[])

    @classmethod
    def restore(cls, record):
        data = record["completion_feedback"]
        model = CompletionModel(tuple(data["atoms"]), tuple(map(tuple, data["groups"])), data["turn"],
                                data["completion_weight"], tuple(map(tuple, data["rewards"])))
        starts = {tuple(state): weight for state, weight in data["starts"]}
        return DeadlineController(cls(model, tuple(data["commands"]), starts, data["floor"], record["fallback"], data["visible"]))
