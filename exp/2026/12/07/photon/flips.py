import argparse
import collections
import itertools

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import min_weight_full_bipartite_matching

HEX = [np.array(h) for h in itertools.product((-1, 1), repeat=3)]


class Lattice:
    def __init__(self, n, seed):
        self.n, self.s = n, 2 * n
        self.ev = np.array(list(itertools.product(range(0, self.s, 2), repeat=3)))
        self.m = len(self.ev)
        self.onb = np.stack([self.oidx(self.ev + h) for h in HEX], axis=1)
        self.enb = [[] for _ in range(self.m)]
        for i in range(self.m):
            for j in self.onb[i]:
                self.enb[j].append(i)
        rng = np.random.default_rng(seed)
        rows = np.repeat(np.arange(self.m), 8)
        g = csr_matrix(
            (1.0 + rng.random(rows.size), (rows, self.onb.ravel())),
            shape=(self.m, self.m),
        )
        r, c = min_weight_full_bipartite_matching(g)
        self.ref = np.empty(self.m, dtype=int)
        self.ref[r] = c
        self.plaq = self.plaquettes()
        self.plaq_of_e = collections.defaultdict(list)
        for k, (e1, o1, e2, o2) in enumerate(self.plaq):
            self.plaq_of_e[e1].append(k)
            self.plaq_of_e[e2].append(k)

    def oidx(self, q):
        q = (q - 1) % self.s
        return (q[..., 0] // 2 * self.n + q[..., 1] // 2) * self.n + q[..., 2] // 2

    def eidx(self, p):
        p = p % self.s
        return (p[..., 0] // 2 * self.n + p[..., 1] // 2) * self.n + p[..., 2] // 2

    def plaquettes(self):
        seen, out = set(), []
        for i in range(self.m):
            e = self.ev[i]
            for a, b, c in itertools.product(range(8), repeat=3):
                d = HEX[a] - HEX[b] + HEX[c]
                if (
                    a == b
                    or b == c
                    or not any((d == h).all() for h in HEX)
                    or (d == HEX[a]).all()
                ):
                    continue
                o1 = self.oidx(e + HEX[a])
                e2 = self.eidx(e + HEX[a] - HEX[b])
                o2 = self.oidx(e + HEX[a] - HEX[b] + HEX[c])
                if e2 == i or o1 == o2:
                    continue
                key = (min(i, e2), max(i, e2), min(o1, o2), max(o1, o2))
                if key not in seen:
                    seen.add(key)
                    out.append((i, o1, e2, o2))
        return out


class State:
    def __init__(self, lat, order, rule="rotor"):
        self.rule = rule
        self.lat = lat
        self.pe = lat.ref.copy()
        self.po = np.empty(lat.m, dtype=int)
        self.po[self.pe] = np.arange(lat.m)
        self.locked = set()
        self.ptr = collections.defaultdict(int)
        self.order = order
        self.slides = 0
        self.flips = 0

    def pop(self, q):
        return q.popleft() if self.order == "fifo" else q.pop()

    def force(self, e, o):
        lat = self.lat
        o_old, e_old = self.pe[e], self.po[o]
        self.pe[e], self.po[o] = o, e
        self.locked.add(e)
        mono = []
        if o_old != o:
            self.po[o_old] = -1
            mono.append(("o", o_old))
        if e_old != e:
            self.pe[e_old] = -1
            mono.append(("e", e_old))
        return mono

    def walk(self, mono, cap=100000):
        lat = self.lat
        q = collections.deque(mono)
        touched = set()
        while q and self.slides < cap:
            kind, x = self.pop(q)
            if (kind == "e" and self.pe[x] >= 0) or (kind == "o" and self.po[x] >= 0):
                continue
            nb = lat.onb[x] if kind == "e" else lat.enb[x]
            start = self.ptr[(kind, x)]
            ranked = [nb[(start + i) % len(nb)] for i in range(len(nb))]
            if self.rule == "gradient":
                ranked.sort(key=lambda y: -self.gain(kind, x, y))
            for y in ranked:
                self.ptr[(kind, x)] = (self.ptr[(kind, x)] + 1) % len(nb)
                if kind == "e":
                    z = self.po[y]
                    if z < 0:
                        self.pe[x], self.po[y] = y, x
                        touched |= {x}
                        break
                    if z in self.locked:
                        continue
                    self.pe[x], self.po[y], self.pe[z] = y, x, -1
                    touched |= {x, z}
                    q.append(("e", z))
                else:
                    z = self.pe[y]
                    if z < 0:
                        self.po[x], self.pe[y] = y, x
                        touched |= {y}
                        break
                    if y in self.locked:
                        continue
                    self.po[x], self.pe[y], self.po[z] = y, x, -1
                    touched |= {y}
                    q.append(("o", z))
                self.slides += 1
                break
        return touched

    def gain(self, kind, x, y):
        ref = self.lat.ref
        if kind == "e":
            z = self.po[y]
            if z < 0:
                return 10
            if z in self.locked:
                return -10
            return int(ref[x] == y) - int(ref[z] == y)
        z = self.pe[y]
        if z < 0:
            return 10
        if y in self.locked:
            return -10
        return int(ref[y] == x) - int(ref[y] == z)

    def relax(self, touched):
        lat = self.lat
        q = collections.deque(k for e in touched for k in lat.plaq_of_e[e])
        while q:
            k = self.pop(q)
            e1, o1, e2, o2 = lat.plaq[k]
            if e1 in self.locked or e2 in self.locked:
                continue
            if self.pe[e1] == o1 and self.pe[e2] == o2:
                new = (o2, o1)
            elif self.pe[e1] == o2 and self.pe[e2] == o1:
                new = (o1, o2)
            else:
                continue
            gain = sum(
                int(o == lat.ref[e]) - int(self.pe[e] == lat.ref[e])
                for e, o in ((e1, new[0]), (e2, new[1]))
            )
            if gain <= 0:
                continue
            self.pe[e1], self.pe[e2] = new
            self.po[new[0]], self.po[new[1]] = e1, e2
            self.flips += 1
            q.extend(lat.plaq_of_e[e1] + lat.plaq_of_e[e2])

    def changed(self):
        return int((self.pe != self.lat.ref).sum())

    def monomers(self):
        return int((self.pe < 0).sum())


def optimum(lat, forced):
    fe = {e for e, _ in forced}
    fo = {o for _, o in forced}
    keep_r = np.array([i for i in range(lat.m) if i not in fe])
    keep_c = np.array([j for j in range(lat.m) if j not in fo])
    rows = np.repeat(np.arange(lat.m), 8)
    cols = lat.onb.ravel()
    w = np.where(lat.ref[rows] == cols, 1.0, 2.0)
    g = csr_matrix((w, (rows, cols)), shape=(lat.m, lat.m))[keep_r][:, keep_c]
    r, c = min_weight_full_bipartite_matching(g)
    pe = lat.ref.copy()
    pe[keep_r[r]] = keep_c[c]
    for e, o in forced:
        pe[e] = o
    return int((pe != lat.ref).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--blocks", default="1,2,3")
    ap.add_argument("--rule", default="rotor")
    args = ap.parse_args()
    lat = Lattice(args.n, args.seed)
    print(
        f"n={args.n}: {lat.m} even + {lat.m} odd cells, {len(lat.plaq)} 4-cell loops",
        flush=True,
    )
    d = HEX[6]
    c0 = np.full(3, args.n - args.n % 2)
    for side in map(int, args.blocks.split(",")):
        block = [c0 + 2 * np.array(o) for o in itertools.product(range(side), repeat=3)]
        forced = [(int(lat.eidx(p)), int(lat.oidx(p + d))) for p in block]
        forced = [(e, o) for e, o in forced if lat.ref[e] != o]
        shift = 0
        while not forced:
            shift += 2
            block = [p + shift for p in block]
            forced = [
                (int(lat.eidx(p)), int(lat.oidx(p + d)))
                for p in block
                if lat.ref[lat.eidx(p)] != lat.oidx(p + d)
            ]
        res = {}
        for order in ("fifo", "lifo"):
            st = State(lat, order, args.rule)
            touched = set()
            for e, o in forced:
                touched |= st.walk(st.force(e, o))
            before = st.changed()
            st.relax(touched | {e for e, _ in forced})
            res[order] = (
                before,
                st.changed(),
                st.monomers(),
                st.slides,
                st.flips,
                st.pe.copy(),
            )
        same = (res["fifo"][5] == res["lifo"][5]).all()
        opt = optimum(lat, forced)
        for order in ("fifo", "lifo"):
            b, a, mo, sl, fl, _ = res[order]
            print(
                f"block {side}^3 forced {len(forced)} [{order}]: slides {sl}, pairs changed after walk {b}, "
                f"after relax {a} ({fl} flips), monomers left {mo}; global optimum {opt}",
                flush=True,
            )
        print(f"  fifo and lifo final states identical: {same}", flush=True)


if __name__ == "__main__":
    main()
