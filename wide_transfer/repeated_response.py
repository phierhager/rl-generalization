"""Reuse a fitted response on later entries with the same observed history feature."""

from wide_transfer.decision_history import ResponsePolicy


class RepeatedResponsePolicy(ResponsePolicy):
    """Propose a response at each eligible entry for independent whole-policy auditing."""

    def decision(self, context):
        rule = self.rules.get(context.observation)
        if rule is None or not self.available(context):
            return None
        feature, commands = rule
        key = context.observation, feature(context.history)
        command = commands.get(key[1])
        if command is not None:
            return key, command
        return None
