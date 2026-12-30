import numpy as np

HEX = [(a, b, c) for a in (0, 1) for b in (0, 1) for c in (0, 1)]
SQ = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
A_SQ, A_HEX = 1 / 8, 3 * np.sqrt(3) / 16
rng = np.random.default_rng(1)
print(
    "Kelvin (BCC) cells, cube spacing 1, cell volume 1/2. Ball of radius r (cells whose centre is inside), averaged over 20 random centres."
)
print(
    "  volume: 3 x cells x 1/2 / r^3 / 4 -> pi ; surface: exposed faces (hex + square areas) / r^2 / 4 -> pi if the staircase converged"
)
for R in (1, 2, 4, 8, 16, 32, 64):
    vol, area, nsq, nhex = [], [], [], []
    for _ in range(20):
        c0 = rng.random(3)
        m = int(R) + 3
        g = np.indices((2 * m,) * 3).reshape(3, -1).T - m
        e = g.astype(float)
        o = e + 0.5
        inE = np.linalg.norm(e - c0, axis=1) <= R
        inO = np.linalg.norm(o - c0, axis=1) <= R
        E = {tuple(x) for x in g[inE]}
        O = {tuple(x) for x in g[inO]}
        hs = sq = 0
        for x in E:
            for h in HEX:
                for s in (1, -1):
                    y = (
                        x[0] + (h[0] if s == 1 else h[0] - 1),
                        x[1] + (h[1] if s == 1 else h[1] - 1),
                        x[2] + (h[2] if s == 1 else h[2] - 1),
                    )
                    pass
        Ea = g[inE]
        Oa = g[inO]

        def member(S, pts):
            return np.array([tuple(p) in S for p in pts])

        for d in HEX:
            d = np.array(d)
            hs += int((~member(O, Ea + d - 1)).sum()) + int(
                (~member(E, Oa - d + 1)).sum()
            )
        for d in SQ:
            d = np.array(d)
            for s in (1, -1):
                sq += int((~member(E, Ea + s * d)).sum()) + int(
                    (~member(O, Oa + s * d)).sum()
                )
        n = len(E) + len(O)
        vol.append(3 * n * 0.5 / R**3 / 4)
        area.append((hs * A_HEX + sq * A_SQ) / R**2 / 4)
    print(
        f"  r {R:3d} cells: volume pi_eff {np.mean(vol):.5f} (+-{np.std(vol):.5f}), surface pi_eff {np.mean(area):.4f} (+-{np.std(area):.4f})",
        flush=True,
    )
