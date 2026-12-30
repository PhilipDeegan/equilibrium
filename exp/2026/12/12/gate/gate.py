import numpy as np

HEX_E = [(a, b, c) for a in (0, -1) for b in (0, -1) for c in (0, -1)]
HEX_O = [(a, b, c) for a in (0, 1) for b in (0, 1) for c in (0, 1)]
SQ = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]


def roll(a, o):
    return np.roll(a, shift=(-o[0], -o[1], -o[2]), axis=(0, 1, 2))


def unroll(a, o):
    return np.roll(a, shift=o, axis=(0, 1, 2))


class Gate:
    def __init__(self, n, T=2, floor=1, J=1, Toff=None):
        self.n, self.T, self.floor, self.J = n, T, floor, J
        self.Toff = T if Toff is None else Toff
        self.on = [np.zeros((n, n, n), bool), np.zeros((n, n, n), bool)]
        self.s = [
            np.full((n, n, n), floor, np.int64),
            np.full((n, n, n), floor, np.int64),
        ]
        self.p = [np.zeros((n, n, n), np.int64), np.zeros((n, n, n), np.int64)]
        self.ground = [np.zeros((n, n, n), bool), np.zeros((n, n, n), bool)]
        self.dirs = [
            [(1, o) for o in HEX_E] + [(0, o) for o in SQ],
            [(0, o) for o in HEX_O] + [(1, o) for o in SQ],
        ]

    def pos(self):
        g = np.indices((self.n,) * 3).transpose(1, 2, 3, 0).astype(float)
        return [g, g + 0.5]

    def step(self):
        moves = []
        for k in (0, 1):
            nb = np.stack([roll(self.s[t], o) for t, o in self.dirs[k]])
            d = self.s[k][None] - nb
            best = d.max(0)
            rank = (np.arange(14)[:, None, None, None] - self.p[k][None]) % 14
            key = np.where(d == best[None], rank, 99)
            ch = key.argmin(0)
            send = (
                np.where(self.on[k], best >= self.Toff, best >= self.T)
                & ~self.ground[k]
            )
            self.on[k] = send
            moves.append((k, ch, send))
        sent = 0
        for k, ch, send in moves:
            self.p[k] = np.where(send, (ch + 1) % 14, self.p[k])
            self.s[k] -= self.J * send
            sent += int(send.sum())
            for j, (t, o) in enumerate(self.dirs[k]):
                self.s[t] += self.J * unroll(send & (ch == j), o)
        absorbed = 0
        for k in (0, 1):
            extra = np.where(self.ground[k], self.s[k] - self.floor, 0)
            absorbed += int(extra.sum())
            self.s[k] -= extra
        return sent, absorbed

    def total(self):
        return int(self.s[0].sum() + self.s[1].sum())
