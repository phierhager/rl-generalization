"""Monitor controllers that lack an inherited protected pressure check."""

from unittest.mock import patch

from wide_transfer import checked_coherent_event_service as coherent
from wide_transfer import public_segment_count_transfer as circuit_settings


BASE_RENEWAL = coherent.Renewal
FAST_PERIOD = 1024


class Renewal(BASE_RENEWAL):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.circuit_policy = None
        self.uncovered = False

    def pair_wrapper(self, pair):
        parent = super().pair_wrapper(pair)

        def examine(native, checked, reference, policy, mode, order, score, floor):
            start = self.world.spent
            result = parent(native, checked, reference, policy, mode, order, score, floor)
            self.uncovered = self.active is None or self.active[1] is not policy or self.active[2] is None
            if self.uncovered and self.probe_pairs:
                if policy is not self.circuit_policy:
                    self.through = start
                self.circuit_policy = policy
                self.active = checked, policy, score
            return result

        return examine

    def probe(self, number, seed):
        if self.uncovered and self.probe_pairs and self.active:
            return self.test_circuit(number, seed)
        return super().probe(number, seed)


class FastRenewal(Renewal):
    def probe(self, number, seed):
        if self.uncovered:
            return None, False
        return super().probe(number, seed)

    def watch_type(self, watch):
        inherited, renewal = super().watch_type(watch), self

        class Watch(inherited):
            def __init__(self, *args, **kwargs):
                self.circuit_seed = f'{renewal.seed}:cue-lease:{renewal.leases}'
                super().__init__(*args, **kwargs)
                self.circuit_number = 0

            def alarm(self, candidate, baseline):
                cause = super().alarm(candidate, baseline)
                if cause is not None or not (renewal.uncovered and renewal.probe_pairs and renewal.active):
                    return cause
                with patch.object(circuit_settings, 'RENEWAL_PERIOD', FAST_PERIOD):
                    cause, tested = renewal.test_circuit(self.circuit_number, self.circuit_seed)
                self.circuit_number += int(tested)
                return cause

        return Watch

