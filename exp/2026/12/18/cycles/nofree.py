import argparse
import hashlib
import itertools
import time
from collections import deque
from multiprocessing import Pool

import numpy as np

HEX = [(a, b, c) for a in (1, -1) for b in (1, -1) for c in (1, -1)]
AX = [(2, 0, 0), (-2, 0, 0), (0, 2, 0), (0, -2, 0), (0, 0, 2), (0, 0, -2)]
SCHED = 48


class World:
    def __init__(self, n, occ, bg, extra, constrain, pairs):
        self.L = 2 * n
        self.occ = set(occ)
        self.bg = bg
        self.st = dict(extra)
        self.constrain = constrain
        self.pairs = pairs
        self.t = 0

    def w(self, p):
        L = self.L
        return (p[0] % L, p[1] % L, p[2] % L)

    def add(self, p, o):
        return self.w((p[0] + o[0], p[1] + o[1], p[2] + o[2]))

    def nb(self, p):
        return [self.add(p, o) for o in HEX]

    def s(self, p):
        return self.bg + self.st.get(p, 0)

    def put(self, p, v):
        d = v - self.bg
        if d:
            self.st[p] = d
        else:
            self.st.pop(p, None)

    def walls_at(self, sites, occ):
        seen, wsum = set(), 0
        for p in sites:
            for q in self.nb(p):
                e = (p, q) if p < q else (q, p)
                if e in seen:
                    continue
                seen.add(e)
                wsum += (p in occ) != (q in occ)
        return wsum

    def isolated_near(self, sites, occ):
        chk = set()
        for p in sites:
            chk.add(p)
            chk.update(self.nb(p))
        return any(p in occ and not any(q in occ for q in self.nb(p)) for p in chk)

    def walls(self):
        return sum((q not in self.occ) for p in self.occ for q in self.nb(p))

    def total(self):
        return self.walls() + sum(self.st.values())

    def attempt(self, old, new):
        if any(q in self.occ for q in new if q not in old):
            return False
        occ2 = (self.occ - set(old)) | set(new)
        region = set(old) | set(new)
        dW = self.walls_at(region, occ2) - self.walls_at(region, self.occ)
        if self.constrain and self.isolated_near(region, occ2):
            return False
        payers = sorted(set(old) | set(new))
        if dW > 0:
            have = sum(self.s(p) for p in payers)
            if have < dW:
                return False
            need = dW
            for p in payers:
                take = min(self.s(p), need)
                self.put(p, self.s(p) - take)
                need -= take
        elif dW < 0:
            gain = -dW
            tgt = sorted(new)
            for i in range(gain):
                p = tgt[i % len(tgt)]
                self.put(p, self.s(p) + 1)
        self.occ = occ2
        return True

    def topple(self):
        hot = [p for p, d in self.st.items() if self.bg + d >= 8]
        for p in sorted(hot):
            self.put(p, self.s(p) - 8)
            for q in self.nb(p):
                self.put(q, self.s(q) + 1)
        return len(hot)

    def step(self):
        o = HEX[self.t % 8]
        moves = 0
        for p in sorted(self.occ):
            if p in self.occ:
                moves += self.attempt([p], [self.add(p, o)])
        if self.pairs:
            v = AX[(self.t // 8) % 6]
            done = set()
            for p in sorted(self.occ):
                if p in done or p not in self.occ:
                    continue
                for q in self.nb(p):
                    if q in self.occ and q not in done and p < q:
                        if self.attempt([p, q], [self.add(p, v), self.add(q, v)]):
                            done.update([self.add(p, v), self.add(q, v)])
                            moves += 1
                            break
        self.topple()
        self.t += 1
        return moves


def grow(n, k, rng, c):
    cl = {c}
    while len(cl) < k:
        p = sorted(cl)[rng.integers(len(cl))]
        o = HEX[rng.integers(8)]
        cl.add(
            ((p[0] + o[0]) % (2 * n), (p[1] + o[1]) % (2 * n), (p[2] + o[2]) % (2 * n))
        )
    return cl


def comps(wd):
    left, out = set(wd.occ), []
    while left:
        s = left.pop()
        dq, size = deque([s]), 1
        while dq:
            p = dq.popleft()
            for q in wd.nb(p):
                if q in left:
                    left.remove(q)
                    dq.append(q)
                    size += 1
        out.append(size)
    return sorted(out, reverse=True)


def ref(wd):
    return min(wd.occ)


def key(wd):
    r = ref(wd)
    sh = lambda p: wd.w((p[0] - r[0], p[1] - r[1], p[2] - r[2]))
    h = hashlib.blake2b(digest_size=16)
    h.update(repr(sorted(sh(p) for p in wd.occ)).encode())
    h.update(repr(sorted((sh(p), d) for p, d in wd.st.items())).encode())
    return h.digest(), r


def spread(wd, main_only=True):
    r = np.array(ref(wd), float)
    L = wd.L
    P = np.array(sorted(wd.occ), float)
    d = ((P - r) + L / 2) % L - L / 2
    d -= d.mean(0)
    return float(np.sqrt((d**2).sum(1).mean()) / 2)


def run(args):
    n, k, bg, e, seed, tmax, constrain, pairs, amb = args
    rng = np.random.default_rng(seed)
    c = (n, n, n)
    occ = grow(n, k, rng, c)
    extra = {}
    for _ in range(e):
        p = sorted(occ)[rng.integers(len(occ))]
        extra[p] = extra.get(p, 0) + 1
    for _ in range(amb):
        while True:
            p = tuple(int(2 * x) for x in rng.integers(0, n, 3))
            q = (p[0] + 1, p[1] + 1, p[2] + 1)
            if (
                min(abs(((a - b) + n) % (2 * n) - n) for a, b in zip(p, c)) > 4
                and p not in occ
                and q not in occ
            ):
                occ |= {p, q}
                break
    wd = World(n, occ, bg, extra, constrain, pairs)
    T0, M0 = wd.total(), len(wd.occ)
    c0 = comps(wd)
    seen, out, moves = {}, None, 0
    for t in range(tmax + 1):
        if t % SCHED == 0:
            kk, r = key(wd)
            if kk in seen:
                t1, r1 = seen[kk]
                sh = tuple(int(((a - b) + n) % (2 * n) - n) for a, b in zip(r, r1))
                out = (t1, t - t1, sh)
                break
            seen[kk] = (t, r)
        moves += wd.step()
    cs = comps(wd)
    kind = "open" if out is None else ("bounded" if out[2] == (0, 0, 0) else "moving")
    return (
        k,
        bg,
        e,
        seed,
        kind,
        out,
        c0[0],
        cs[:4],
        len(cs),
        spread(wd),
        moves / max(t, 1),
        wd.total() == T0 and len(wd.occ) == M0,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--ks", default="8,16,24")
    ap.add_argument("--bgs", default="0,1,2,3")
    ap.add_argument("--es", default="0")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--tmax", type=int, default=48000)
    ap.add_argument("--constrain", type=int, default=1)
    ap.add_argument("--pairs", type=int, default=1)
    ap.add_argument("--amb", type=int, default=0)
    ap.add_argument("--procs", type=int, default=6)
    a = ap.parse_args()
    t0 = time.time()
    jobs = [
        (a.n, int(k), int(b), int(e), s, a.tmax, a.constrain, a.pairs, a.amb)
        for k, b, e, s in itertools.product(
            a.ks.split(","), a.bgs.split(","), a.es.split(","), range(a.seeds)
        )
    ]
    print(
        f"nofree: BCC sites, one cluster of k in an empty vacuum, periodic {a.n}^3 cells; single hops (one hex direction per tick) and "
        f"{'pair translations (two bonded sites move together)' if a.pairs else 'no pair moves'}; no move may leave an isolated site {bool(a.constrain)}; "
        f"wall change paid from the pooled stores of the involved sites, released energy to the new sites, stores topple at 8; stores bg + e on cluster; "
        f"ambient free pairs {a.amb}; full state compared every {SCHED} ticks up to translation, tmax {a.tmax}; {len(jobs)} runs",
        flush=True,
    )
    with Pool(a.procs) as p:
        for k, b, e, s, kind, out, c0, cs, nc, rg, mv, ok in p.imap(run, jobs):
            o = (
                "-"
                if out is None
                else f"enters {out[0]} period {out[1]} shift {out[2]}"
            )
            print(
                f"  k {k:3d} bg {b} e {e} seed {s}: {kind:7s} {o} | pieces {nc}, largest {cs} (start {c0}) | spread {rg:.2f} | moves/tick {mv:.3f} | E, count kept {ok} | {time.time() - t0:.0f}s",
                flush=True,
            )


if __name__ == "__main__":
    main()
