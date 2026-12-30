"""von Neumann's measurement model, The Undivided Universe sec. 2.4, eqs (2.1)-(2.5), worked numerically.

Units: hbar = 1. The observed system has an observable O with eigenvalues O_n and eigenstates psi_n(x); we never need
x itself, only the label n, so the system is just a list of amplitudes C_n. The apparatus is one coordinate y (the
pointer), starting as a Gaussian packet phi0(y) of width sigma.

(2.1) Psi0 = phi0(y) sum_n C_n psi_n(x)          product state: pointer and system independent
(2.2) H_I  = lambda O (i hbar d/dy)               the coupling, as printed (see SIGN below)
(2.3) i hbar dPsi/dt = H_I Psi                    Schroedinger's equation with only H_I (impulsive measurement)
(2.4) Psi = sum_n C_n psi_n(x) phi0(y - lambda O_n dt)   each branch's pointer is shifted by lambda O_n dt
(2.5) lambda dt dO_n >> 1                         shifts differ by much more than the packet width (sigma = 1 here)

SIGN: with H_I = +i hbar lambda O d/dy, (2.3) gives dPsi/dt = lambda O dPsi/dy, whose solution is
phi0(y + lambda O_n t): the packet moves to -y. (2.4)'s phi0(y - lambda O_n t) needs H_I = -i hbar lambda O d/dy =
lambda O p_y (p_y = -i hbar d/dy, the pointer's momentum). Only the direction of the pointer's motion changes; nothing
else in the argument depends on it. Both are integrated below so the difference can be seen.
"""

import numpy as np

# grid for the pointer coordinate y
L, N = 80.0, 4096
y = np.linspace(-L / 2, L / 2, N, endpoint=False)
dy = y[1] - y[0]
k = (
    2 * np.pi * np.fft.fftfreq(N, d=dy)
)  # wavenumbers: p_y = hbar k, and d/dy -> i k in Fourier space

sigma = 1.0
phi0 = np.exp(-(y**2) / (4 * sigma**2))
phi0 /= np.sqrt((abs(phi0) ** 2).sum() * dy)  # normalised: integral |phi0|^2 dy = 1

# the observed system: three eigenvalues of O and their amplitudes C_n (any normalised choice)
On = np.array([-1.0, 0.0, 1.0])
Cn = np.array([0.6, 0.0 + 0.48j, 0.64])
Cn /= np.linalg.norm(Cn)


def evolve(lam, dt, sign):
    """Solve (2.3) exactly. O is diagonal in the psi_n basis, so each branch n evolves alone under
    i dphi_n/dt = sign * i lam O_n dphi_n/dy, i.e. dphi_n/dt = sign * lam O_n dphi_n/dy. In Fourier space d/dy = i k,
    so phi_n(k, t) = phi0(k) exp(sign * i k lam O_n t): a pure translation of phi0 by -sign * lam O_n t.
    """
    f0 = np.fft.fft(phi0)
    return np.array(
        [np.fft.ifft(f0 * np.exp(sign * 1j * k * lam * o * dt)) for o in On]
    )


def centre(phi):
    w = abs(phi) ** 2
    return (y * w).sum() / w.sum()


print("SIGN check, lam dt = 5: centre of each branch's pointer packet")
for sign, name in [
    (+1, "H_I = +i lam O d/dy (as printed)"),
    (-1, "H_I = -i lam O d/dy = lam O p_y"),
]:
    br = evolve(1.0, 5.0, sign)
    print(
        f"  {name}: "
        + ", ".join(f"O_n {o:+.0f} -> y {centre(b):+.2f}" for o, b in zip(On, br))
    )
print("  (2.4) says y = +lam O_n dt: the second form.\n")

print("(2.5): how separated the branches are, against lam dt dO / sigma (dO = 1 here)")
print(
    "  overlap <phi_n | phi_m> between neighbouring branches = exp(-(lam dt dO)^2 / (8 sigma^2)) for Gaussians"
)
for ldt in [0.0, 0.5, 1.0, 2.0, 4.0, 8.0]:
    br = evolve(1.0, ldt, -1)
    ov = (np.conj(br[0]) * br[1]).sum() * dy
    print(
        f"  lam dt dO = {ldt:4.1f}: overlap {abs(ov):.4f} (formula {np.exp(-(ldt**2) / (8 * sigma**2)):.4f})"
    )
print()

print(
    "What the system 'looks like' after the coupling: its reduced density matrix rho_nm = C_n C_m* <phi_m|phi_n>"
)
for ldt in [0.0, 2.0, 8.0]:
    br = evolve(1.0, ldt, -1)
    S = np.array(
        [[(np.conj(br[m]) * br[n]).sum() * dy for m in range(3)] for n in range(3)]
    )
    rho = np.outer(Cn, np.conj(Cn)) * S
    print(f"  lam dt dO = {ldt}: |rho| =")
    for row in abs(rho):
        print("     " + "  ".join(f"{v:.3f}" for v in row))
print(
    "  diagonal |C_n|^2 never changes; the off-diagonals (interference between results) die as the packets separate.\n"
)

print(
    "Reading the pointer: probability that y lands in each branch's window, at lam dt dO = 8"
)
br = evolve(1.0, 8.0, -1)
dens = sum(
    abs(c) ** 2 * abs(b) ** 2 for c, b in zip(Cn, br)
)  # |Psi|^2 integrated over x (psi_n orthonormal)
for o, c in zip(On, Cn):
    win = abs(y - 8.0 * o) < 4.0
    print(
        f"  window around y = {8.0 * o:+.0f}: P = {dens[win].sum() * dy:.4f},  |C_n|^2 = {abs(c) ** 2:.4f}"
    )
