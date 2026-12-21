import numpy as np
from errfun import photon
from reps import LATS, build, fib
from scipy.special import sph_harm_y


def main():
    D = fib(600)
    th, ph = np.arccos(np.clip(D[:, 2], -1, 1)), np.arctan2(D[:, 1], D[:, 0])
    khs = np.array([0.05, 0.1, 0.2])
    Y = {(l, m): sph_harm_y(l, m, th, ph) for l in range(11) for m in range(-l, l + 1)}
    print(
        "Angular spectrum of the error coefficients (600 directions, real fit over Y_lm up to l 10); power per l = sqrt(sum_m |c_lm|^2 / 4pi)",
        flush=True,
    )
    for name in LATS:
        V, half, faces, rho, L = build(name)
        s = rho ** (1 / 3)
        c0 = photon(name, half, faces, s, 1e-4 * np.array([0, 0, 1.0])).mean() / 1e-4
        W = np.array([[photon(name, half, faces, s, kh * d) for kh in khs] for d in D])
        eps = W.mean(2) / (c0 * khs) - 1
        spl = (W[:, :, 1] - W[:, :, 0]) / W.mean(2)
        x = khs**2
        A = np.stack([x, x**2, x**3], 1)
        co = np.linalg.lstsq(A, eps.T, rcond=None)[0]
        sco = np.linalg.lstsq(A, spl.T, rcond=None)[0]
        print(f"\n{name}", flush=True)
        for lab, f in (
            ("a1 (kh^2)", co[0]),
            ("a2 (kh^4)", co[1]),
            ("split b1", sco[0]),
        ):
            w = 4 * np.pi / len(D)
            pw = []
            for l in range(11):
                c = [w * (f * np.conj(Y[(l, m)])).sum() for m in range(-l, l + 1)]
                pw.append(np.sqrt(sum(abs(v) ** 2 for v in c) / (4 * np.pi)))
            print(
                f"  {lab:10s}: "
                + " ".join(
                    f"l{l} {p:.2e}"
                    for l, p in enumerate(pw)
                    if p > 1e-6 * max(pw) and p > 1e-9
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
