import numpy as np

HEX = [(a, b, c) for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)]
SQ = [(2, 0, 0), (-2, 0, 0), (0, 2, 0), (0, -2, 0), (0, 0, 2), (0, 0, -2)]
COL = np.array((1, 1, 1))


def jumps(graph, col=COL):
    dirs = {tuple(d) for d in (HEX if graph == "hex" else HEX + SQ)}
    hole = [np.zeros(3, dtype=int), col]
    out = []
    for x in range(-4, 5, 2):
        for y in range(-4, 5, 2):
            for z in range(-4, 5, 2):
                p = np.array((x, y, z))
                if (p == 0).all():
                    continue
                pair = [p, p + col]
                if any(tuple(q - h) in dirs for q in pair for h in hole):
                    out.append(tuple(p))
    return out


def union():
    cols = [np.array(c) for c in ((1, 1, 1), (1, 1, -1), (1, -1, 1), (-1, 1, 1))]
    for graph in ("hex", "full"):
        sets = [set(jumps(graph, c)) for c in cols]
        u = set().union(*sets)
        print(
            f"graph {graph}: union over the 4 column orientations: {len(u)} jumps "
            f"(per orientation {[len(x) for x in sets]}); simple-cubic 26-neighbourhood: "
            f"{u == {(x, y, z) for x in (-2, 0, 2) for y in (-2, 0, 2) for z in (-2, 0, 2)} - {(0, 0, 0)}}",
            flush=True,
        )


if __name__ == "__main__":
    for graph in ("hex", "full"):
        v = jumps(graph)
        d = {tuple(np.round(np.array(u) / np.linalg.norm(u), 6)) for u in v}
        print(
            f"graph {graph}: hole-pair jumps to a touching column pair (no trail): {len(v)} translations, "
            f"{len(d)} directions",
            flush=True,
        )
        for u in sorted(v, key=lambda u: (np.linalg.norm(u), u)):
            print(f"   v={u} |v|={np.linalg.norm(u) / 2:.3f} cells", flush=True)

    union()
