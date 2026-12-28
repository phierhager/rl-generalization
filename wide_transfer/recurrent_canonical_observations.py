"""Stabilize context selection under invertible public symbol changes."""


class ObservedAlphabet:
    """Give each public symbol a stable identifier at its first observation."""

    def __init__(self):
        self.indices, self.symbols = {}, []

    def encode(self, symbol):
        identifier = self.indices.get(symbol)
        if identifier is None:
            identifier = len(self.symbols)
            self.indices[symbol] = identifier
            self.symbols.append(symbol)
        return identifier

    def decode(self, identifier):
        return self.symbols[identifier]
