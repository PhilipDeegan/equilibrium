"""Fit beam.py logs: s(x) = sqrt(w0^2 + (th (x - x0))^2) per wavelength, against the Gaussian beam th = lambda / (4 pi w0)."""

import re
import sys

import numpy as np
from scipy.optimize import curve_fit


def fit(path, xmax=135.0):
    txt = open(path).read()
    for blk in re.split(r"\nlambda ", txt)[1:]:
        lam = float(blk.split(":")[0])
        rows = []
        for m in re.finditer(
            r"t\s+(\d+) x\s+(\S+) d\s+\S+: s_y\s+(\S+) s_z\s+(\S+)", blk
        ):
            rows.append(
                (
                    int(m.group(1)),
                    float(m.group(2)),
                    0.5 * (float(m.group(3)) + float(m.group(4))),
                )
            )
        keep = []
        for r in rows:
            if r[1] <= 0 or r[1] > xmax or (keep and r[1] <= keep[-1][1]):
                break
            keep.append(r)
        t = np.array([r[0] for r in keep], float)
        x = np.array([r[1] for r in keep])
        s = np.array([r[2] for r in keep])
        f = lambda x, w0, th, x0: np.sqrt(w0**2 + (th * (x - x0)) ** 2)  # noqa: E731
        (w0, th, x0), _ = curve_fit(f, x, s, p0=(8.0, 0.1, 0.0))
        g = lam / (4 * np.pi * w0)
        v = np.polyfit(t, x, 1)[0]
        print(
            f"{path} lambda {lam:g}: waist {w0:.2f} at x {x0:.1f}, far angle {th:.4f}, Gaussian {g:.4f}, "
            f"ratio {th / g:.3f}, th w0 x 4 pi / lambda {4 * np.pi * th * w0 / lam:.3f}; speed {v:.4f}; "
            f"max resid {np.abs(f(x, w0, th, x0) - s).max():.3f}; rows {len(keep)}"
        )


if __name__ == "__main__":
    for p in sys.argv[1:]:
        fit(p)
