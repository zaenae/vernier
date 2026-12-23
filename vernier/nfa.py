class TooLarge(ValueError):
    pass


class Nfa:
    """Byte-level NFA. Every method adds a piece after state `a` and returns the state where it ends."""

    def __init__(self, limit):
        self.limit = limit
        self.n = 1
        self.eps = []
        self.edges = []

    def new(self):
        self.n += 1
        if self.n > self.limit:
            raise TooLarge(f"schema needs more than {self.limit} states")
        return self.n - 1

    def edge(self, a, lo, hi, b=None):
        b = self.new() if b is None else b
        self.edges.append((a, lo, hi, b))
        return b

    def join(self, ends):
        b = self.new()
        self.eps += [(e, b) for e in ends]
        return b

    def lit(self, a, text):
        for byte in text.encode():
            a = self.edge(a, byte, byte)
        return a

    def oneof(self, a, chars, b=None):
        b = self.new() if b is None else b
        for c in chars.encode():
            self.edge(a, c, c, b)
        return b

    def digits(self, a, n):
        for _ in range(n):
            a = self.edge(a, 48, 57)
        return a

    def digit_loop(self, a):
        b = self.join([a])
        self.edge(b, 48, 57, b)
        return b

    def hex(self, a, n):
        for _ in range(n):
            a = self.oneof(a, "0123456789abcdefABCDEF")
        return a

    def char(self, a, b):
        """One JSON string character from a to b."""
        for lo, hi in [(0x20, 0x21), (0x23, 0x5B), (0x5D, 0x7F)]:
            self.edge(a, lo, hi, b)
        # utf-8, without overlong forms and surrogates
        c1 = self.new()
        c2 = self.new()
        c3 = self.new()
        self.edge(c1, 0x80, 0xBF, b)
        self.edge(c2, 0x80, 0xBF, c1)
        self.edge(c3, 0x80, 0xBF, c2)
        self.edge(a, 0xC2, 0xDF, c1)
        self.edge(self.edge(a, 0xE0, 0xE0), 0xA0, 0xBF, c1)
        self.edge(a, 0xE1, 0xEC, c2)
        self.edge(self.edge(a, 0xED, 0xED), 0x80, 0x9F, c1)
        self.edge(a, 0xEE, 0xEF, c2)
        self.edge(self.edge(a, 0xF0, 0xF0), 0x90, 0xBF, c2)
        self.edge(a, 0xF1, 0xF3, c3)
        self.edge(self.edge(a, 0xF4, 0xF4), 0x80, 0x8F, c2)

        esc = self.lit(a, "\\")
        self.oneof(esc, '"\\/bfnrt', b)
        u = self.lit(esc, "u")
        ends = [self.hex(self.oneof(u, "0123456789abcefABCEF"), 3)]
        d = self.oneof(u, "dD")
        ends.append(self.hex(self.oneof(d, "01234567"), 2))
        high = self.hex(self.oneof(d, "89abAB"), 2)
        low = self.oneof(self.oneof(self.lit(high, "\\u"), "dD"), "cdefCDEF")
        ends.append(self.hex(low, 2))
        self.eps += [(e, b) for e in ends]
