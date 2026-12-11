# 2026-12-09

Carried from 12-08: pair-field collision thresholds (pair/collide.py) converge under uniform x1.5 refinement (no AMR, no prolongation; parameter rescaling = continuum choice).

## Running (pair/)
- angle.py: collision threshold vs angle (pairs (m1,m2) & (-m1,m2): 180, 152, 127, 90, 67, 28 deg), single-packet
  threshold at the same wavevector as reference; opposite rotation senses; amplitude step 0.1.
- collide.py fine handedness scan, n 32: same vs opposite, 1.62-1.78 step 0.02, t 20.

## Design: tension resister (two-component loop, "vorton"), for the proton-like loop only
- Fields: psi1 (as now, couples to the gauge field with q), psi2 (second pair amplitude on the same sites),
  H += kappa2 sum_b |psi2_o - e^{i q2 A} psi2_e|^2 + g2/2 sum (|psi2|^2 - n2)^2 + g12 sum |psi1|^2 |psi2|^2.
- Background: psi1 condensed, psi2 suppressed outside (n2 < 0 effective: g12 n1 > g2 n2), so psi2 can only live
  where psi1 is depleted = inside the loop core. Then psi2 may wind along the loop (no axial line needed outside).
- Test: plain ring (psi2 = 0) shrinks (12-08); ring with psi2 winding N times along the core: radius vs time for
  N = 0..6; equilibrium radius vs N = size by balance (Philip: "if a proton could be smaller it would be").
- Watch: psi2 charge (q2) gives a current along the loop = poloidal flux; q2 = 0 = neutral winding (pressure only).

## Results
- Handedness (collide.py, opposite = net angular momentum 0, same = spins add): n 32: opposite 1.63 +- 0.01, same
  1.73 +- 0.01; refined x1.5 (n 48): opposite 1.61 +- 0.01, same 1.68 +- 0.02 (single 1.9 both). Net-zero
  collisions pinch into loops more easily at both resolutions (gap 0.10 -> ~0.07, persists).
- Angle (angle.py, opposite senses, step 0.1): collision thresholds 180 deg 1.7, 152 1.8, 127 1.9, 90 1.8, 67 2.0
  28 deg 2.0; single packets off the lattice axis do not nucleate up to 2.0 (axis: 1.9). Confounded by lattice
  direction and wavelength (7.2-8.9): a clean (1 - cos) test needs equal lambda and lattice-equivalent directions
  (bigger box or rotated setups).
- vorton.py N 0: ring shrinks 10.2 -> 5.1 as before; psi2 leaves the core (15 % near the ring at t 60): parameters
  do not confine psi2 (bulk mu2 -0.10 too weak / core too narrow).
- vorton.py N 4 (same params): shrinks 10.2 -> 5.5, psi2 fully leaves (0.01). Rerun with g2 0.5, n2 1, g12 1 (core mu2 +0.5, bulk -0.5): vorton2.log.
- vorton2 (g2 0.5, n2 1, g12 1; psi2 neutral; charged psi1 ring q 0.2, R 10, n 48, t 60), radius at t 0/20/40/60:
  N 0: 10.2 / 7.9 / 4.8 / (7.4, ring broken up), psi2 leaves (0.23 near ring at t 60);
  N 4: 10.2 / 9.4 / 8.9 / 10.6, psi2 stays (0.89), barely translates;
  N 8: 10.2 / 10.4 / 10.5 / 11.9, psi2 0.68-0.86: expands.
  The inner winding resists the loop tension: N 4 ~ balanced near R 10, N 8 pushes outward -> equilibrium radius
  grows with N (size by balance). Conditional: picked parameters, t 60 only, one resolution.
- vorton3 (t 150, same params), radius every 10 / mean over t 80-150 / psi2 near ring at t 150:
  N 2: 7.7-10.6, mean 9.6, 0.88; N 4: 7.6-10.6, mean 9.4, 0.72; N 6: 7.9-11.5, mean 9.6, 0.88; N 8: 7.8-12.0,
  mean 8.8, 0.74. All wound loops persist to t 150 oscillating around ~9.5 (N 0 collapsed by t 40). The 12-09
  t-60 "N 8 expands" was a transient of that oscillation: equilibrium radius NOT resolved as a function of N (~ the
  seeded 10). Next: seed different R (6, 14) at fixed N: relax to a common R (true balance) or keep their size?
- Seeded radius at N 4 (vorton4_R6.log, vorton4_R14.log, t 150): R 6: unstable, 3.6-8.5, drifts to ~4, psi2 leaks
  (loop ~ its own core size: a floor); R 14: 14.1 -> 11.9 (t 50) -> holds 11.5-12.0 to t 130 -> 13.2 at t 150
  (slow breathing, not settled); R 10 (earlier): 7.6-10.6. No common radius: each loop breathes around roughly its
  seeded size. Verdict: the inner winding prevents collapse above a floor (~core size) but does not set the size;
  size comes from formation / context, at least here. Conditional: picked params, t 150, one resolution.
- Resolution (numba fused kernels, pair/fast.py: 3.4x on 8 threads, identical to numpy to 5e-16; vorton.py --s):
  N 0 collapse, R/s at t/s 0/10/20/30/40/50/60: s 1: 10.19/9.43/7.88/6.84/4.77/8.40/7.38; s 1.5: 10.18/9.48/7.92/
  6.82/4.34/8.44/7.25; psi2 fraction 0.23 vs 0.19 at the end. Converged (<1 % to t/s 30, collapse point 10 %):
  the unwound loop's collapse is a model property, not the grid. (s 1 numba run reproduces the numpy run exactly.)
