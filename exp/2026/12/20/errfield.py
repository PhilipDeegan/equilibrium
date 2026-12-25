import numpy as np
from helix import helix_A, launch
from remain import RField, observe

sh = (4096, 2, 2)
lam, sig = 32.0, 48.0
print(
    "errfield: error field = integer run - unrounded run (circular packet, lam 32); is it noise or a pattern? share of error "
    "energy co-moving with the packet (within 4 sigma of its centre), dominant wavelength of the error (cells), its turn density "
    "(helicity/energy, 1 = same hand as the packet), and growth with distance",
    flush=True,
)
for mode in ("away", "carry"):
    for K in (300, 1000, 10000):
        A = helix_A(sh, lam, sig, 400, K * lam / (2 * np.pi), 1)
        Fx = RField(sh, 10**9, "away", exact=True)
        Fi = RField(sh, 10**9, mode)
        launch(Fx, A, -1.0)
        launch(Fi, A, -1.0)
        out = []
        for k in range(1, 6401):
            Fx.step()
            Fi.step()
            if k in (800, 3200, 6400):
                _, _, cx, yx, zx = observe(Fx, lam)
                _, _, _, yi, zi = observe(Fi, lam)
                ey, ez = yi - yx, zi - zx
                ee = ey**2 + ez**2
                x = np.arange(sh[0])
                co = ee[np.abs(x - cx) < 4 * sig].sum() / ee.sum()
                spec = np.abs(np.fft.rfft(ey)) ** 2 + np.abs(np.fft.rfft(ez)) ** 2
                kk = np.fft.rfftfreq(sh[0])
                j = int(np.argmax(spec[1:])) + 1
                hel = (
                    (ey * np.gradient(ez) - ez * np.gradient(ey)).sum()
                    / ee.sum()
                    * lam
                    / (2 * np.pi)
                )
                rel = np.sqrt(ee.sum() / (yx**2 + zx**2).sum())
                out.append(
                    f"step {k}: size {rel:.3f}, co-moving {co:.2f}, dominant wavelength {1 / kk[j]:.1f}, turn density {hel:+.2f}"
                )
        print(f"  {mode} K {K}: " + " | ".join(out), flush=True)
