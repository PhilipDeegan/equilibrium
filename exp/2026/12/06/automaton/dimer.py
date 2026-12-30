import argparse

import numpy as np

HEX = [(a, b, c) for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)]
SQ = [(2, 0, 0), (-2, 0, 0), (0, 2, 0), (0, -2, 0), (0, 0, 2), (0, 0, -2)]
OPP_ORDER = [
    HEX[0],
    HEX[7],
    SQ[0],
    SQ[1],
    HEX[1],
    HEX[6],
    SQ[2],
    SQ[3],
    HEX[2],
    HEX[5],
    SQ[4],
    SQ[5],
    HEX[3],
    HEX[4],
]


class Box:
    def __init__(self, n, graph):
        self.n = n
        self.dirs = [d for d in OPP_ORDER if graph == "full" or d in HEX]
        self.size = 2 * n
        pts = [
            (x, y, z)
            for x in range(self.size)
            for y in range(self.size)
            for z in range(self.size)
            if x % 2 == y % 2 == z % 2
        ]
        self.pts = np.array(pts)
        self.index = {p: i for i, p in enumerate(pts)}
        s = self.size
        self.nb = np.array(
            [
                [
                    self.index[
                        ((p[0] + d[0]) % s, (p[1] + d[1]) % s, (p[2] + d[2]) % s)
                    ]
                    for d in self.dirs
                ]
                for p in pts
            ]
        )
        self.face_of = [{int(j): k for k, j in enumerate(row)} for row in self.nb]

    def wrap_disp(self, a, b):
        d = self.pts[b] - self.pts[a]
        return (d + self.n) % self.size - self.n


def columnar(box):
    partner = np.full(len(box.pts), -1)
    k = box.dirs.index((1, 1, 1))
    for i, p in enumerate(box.pts):
        if p[0] % 2 == 0:
            j = box.nb[i, k]
            partner[i], partner[j] = j, i
    return partner


def run(box, rule, steps):
    partner = columnar(box)
    a = box.index[(box.n - box.n % 2, box.n - box.n % 2, box.n - box.n % 2)]
    b = partner[a]
    partner[a] = partner[b] = -1
    mono = [a, b]
    last = [None, None]
    start = list(mono)
    seen = {}
    maxd = 0.0
    visited = set(mono)
    for t in range(steps):
        key = (tuple(mono), tuple(last), hash(partner.tobytes()))
        if key in seen:
            return dict(
                end="cycle", t=t, period=t - seen[key], maxd=maxd, visited=len(visited)
            )
        seen[key] = t
        w = t % 2
        c = mono[w]
        nf = len(box.dirs)
        k0 = 0 if rule == "fixed" or last[w] is None else (last[w] + 1) % nf
        for s in range(nf):
            k = (k0 + s) % nf
            bcell = box.nb[c, k]
            if bcell == mono[1 - w]:
                partner[c], partner[bcell] = bcell, c
                return dict(end="annihilated", t=t + 1, maxd=maxd, visited=len(visited))
            if partner[bcell] >= 0 and partner[bcell] != c:
                cnew = partner[bcell]
                partner[c], partner[bcell] = bcell, c
                partner[cnew] = -1
                mono[w] = cnew
                last[w] = box.face_of[cnew][int(bcell)]
                visited.add(cnew)
                maxd = max(
                    maxd, float(np.linalg.norm(box.wrap_disp(start[w], cnew))) / 2
                )
                break
    return dict(end="running", t=steps, maxd=maxd, visited=len(visited))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--steps", type=int, default=200000)
    args = ap.parse_args()
    for graph in ("hex", "full"):
        box = Box(args.n, graph)
        for rule in ("fixed", "after-arrival"):
            r = run(box, rule, args.steps)
            print(
                f"graph {graph:4s} rule {rule:13s} cells {len(box.pts)}: {r}",
                flush=True,
            )


if __name__ == "__main__":
    main()
