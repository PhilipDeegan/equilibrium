# 2026-12-10

Resuming agent.md TODO 1 (resolution check of the pair-loop results). 12-09: N 0 collapse converged s 1 vs 1.5.

## N 4, R 10 breathing at s 1.5 (pair/res_N4_R10_s15.log, 72^3, numba 6 threads, 72 min)
Converged against s 1 (12/09/pair/vorton3_N4.log). R/s vs t/s, every 10:
- s 1   : 10.19 10.11 9.36 8.88 8.91 10.49 10.60 10.49 9.57 10.08 10.62 10.64 9.10 7.63 7.94 10.00
- s 1.5 : 10.18 10.16 9.35 8.85 8.97 10.50 10.53 10.39 9.58 10.16 10.59 10.54 9.29 7.74 7.96 10.14
Max |dR/s| 0.19 (t/s 120, 130), same period and amplitude, z drift same (-2.23 vs -2.16), psi2 near-ring fraction same (0.72 at t/s 150).
Breathing is a property of the rule, not of the cell. Energy drift 1.4e-6 vs 1.5e-9 (RK4 dt; still negligible).
Remaining: R 6 floor, R 14 settle vs breathe at s 1.5.

## R 6 and R 14 at s 1.5 (pair/res_N4_R6_s15.log, res_N4_R14_s15.log)
- R 14: converged. R/s within 0.25 of s 1 at every sample: 14.1 -> 11.9 (t/s 50) -> holds 11.6-12.1 -> 13.0 (s 1: 13.2) at t/s 150; psi2 0.96 both.
- R 6: same as s 1 to t/s 60 (within 0.15, psi2 fractions within 0.01), then the trajectories split (t/s 70: 8.11 vs 6.58, t/s 100: 4.88 vs 7.47).
  Same class at both: unstable, swings 3.3-8.6, ends ~4 (4.13 vs 3.89), psi2 near ring ~0.6 (0.61 vs 0.63).
  The split is sensitivity to small differences (chaotic), not a resolution trend: the statistics agree, the path does not.
  t/s 20 sample (radius 1.9/3.7, fraction 0.01/0.07) is a detector miss (loop pinched), at both s.
Resolution check (agent.md TODO 1) done for s 1 vs 1.5: N 0 collapse, N 4 R 10 breathing, R 14 settle, R 6 floor all converged
(R 6 statistically). No sign of irreducibility at this step. s 2 (n 96) not run: ~2.4x cost per case.

## Floor survival, s 1, 48^3, numba 6 threads (pair/floor_*.log, 17:07-17:56)
- N 4 R 6 to t 400: after the chaotic phase (t < 150) settles at R 4.2 +- 0.3 from t 150 to 400, core cells steady ~1800
  (seed 1738), psi2 near ring recovers 0.63 -> 0.75. A persistent smallest state, not a slow death.
- N 4 seeded R 4: breaks up (t 10 on: core cells 2-460, psi2 near ring 0.07-0.43, radius readout meaningless).
  Seeded at the size the R 6 loop relaxes to, it does not survive: the seed is not that state (path matters).
- N 2 R 6: holds 6.1-6.9, psi2 0.89-0.96, no shrink. Quiet.
- N 6 R 6: breaks up like N 4 R 4 (psi2 near ring ~0.2).
Reading: the floor depends on N (more winding per perimeter -> breaks; N 2 holds where N 4 shrinks), and the R 4 floor state
is reached dynamically but not by seeding. Radius readout unreliable when core cells < ~300.

## Basin of the N 4 floor (pair/basin_*.log, s 1, t 250; vorton.py gained --ex --tilt --off and a centroid-distance / ellipse-axes readout)
Floor reference (R 6 circle): rho-mean 4.2 +- 0.3 == centroid distance ~4.5-4.8, psi2 near ring 0.70-0.75.
- tilt 30 deg, offset 6: same trajectory as the R 6 circle, end at centroid distance 4.5 / 4.75, round (axes 4.5/4.0, 4.6/4.6),
  psi2 0.70. Rigid moves only: shows no lattice anchoring (direction or position), not a basin.
- ellipse 9 x 6 (R 6, ex 1.5): does not round out by t 250. Axes swing 5.5-13.6 by 3.6-7.6, centroid distance 5.4-9.7
  (last 100: 5.4-7.6), psi2 near ring rises to 0.80. A shape oscillation that is not damping out yet.
- R 8 circle: breathes 8-10.5 to t 90, then shrinks to 5.8 by t 250, still drifting down slowly (6.2 -> 5.8 over t 190-250),
  round, psi2 0.80. Not at the floor by t 250.
Open: real deformations have not reached the floor in t 250; longer runs (t 600) would decide attractor vs separate states.

## Tomorrow
Basin continued: R 8 and ellipse (--ex 1.5 --R 6) to t 600 at N 4, s 1, 3 threads each, to see whether they reach the floor.
cd exp/2026/12/10/pair; unset OMP_NUM_THREADS; NUMBA_NUM_THREADS=3; P="--fast --n 48 --g2 0.5 --n2 1.0 --g12 1.0 --Ns 4 --tend 600"
