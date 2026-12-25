import sys

import numpy as np

tag = sys.argv[1]
for b in sys.argv[2:]:
    Z = [np.load(f"runs/echo/{tag}_b{b}_o{o}.npz") for o in (0, 1, 2)]
    P = [z["P"] for z in Z]
    dt, t1, t2, om0 = (float(Z[0][k]) for k in ("dt", "t1", "t2", "om0"))
    d = P[0] - P[1] - P[2]
    win = int(round(2 * np.pi / om0 / dt))
    env = np.sqrt(np.convolve(d**2, np.ones(win) / win, mode="same") * 2)
    e1 = np.sqrt(np.convolve(P[1] ** 2, np.ones(win) / win, mode="same") * 2)
    t = np.arange(len(d)) * dt
    te = 2 * t2 - t1

    def pk(e, lo, hi):
        m = (t >= lo) & (t < hi)
        return e[m].max()

    print(
        f"beta {b}: pulse-made (full - singles) envelope: at pulse 2 {pk(env, t2 - 10, t2 + 15):.2e}, between {pk(env, t2 + 20, te - 20):.2e}, "
        f"at echo time {pk(env, te - 15, te + 15):.2e} (t of max {t[(t >= te - 15) & (t < te + 15)][np.argmax(env[(t >= te - 15) & (t < te + 15)])]:.0f}), after {pk(env, te + 20, te + 45):.2e}; "
        f"pulse-1 response {pk(e1, t1 - 10, t1 + 15):.2e}"
    )
    print("   every 10: " + " ".join(f"{env[i]:.1e}" for i in range(0, len(d), 25)))
