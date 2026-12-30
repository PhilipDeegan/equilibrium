# 2026-12-11

Code: pair/ copied from 12/10/pair (vorton.py with --ex --tilt --off).

## Basin to t 600 (pair/basin_R8_t600.log, basin_ellipse_t600.log; N 4, s 1, 48^3, 3 threads each, ~50 min)
Neither reaches the R 6 floor (centroid distance ~4.6, psi2 near ring 0.70-0.75).
- R 8 circle: round, centroid distance 5.79 +- 0.18 (t 250-400), 5.72 +- 0.13 (400-600), 5.67 (500-600); psi2 0.82-0.83.
  Settled, at most a very slow drift (~0.1 per 200).
- Ellipse 9 x 6: keeps a shape oscillation (axes ~9 x 4 <-> 5.5 x 5, period ~70-80), damping slowly (spread 0.49 -> 0.35 -> 0.28);
  mean centroid distance 6.15 -> 6.03; psi2 0.83.
So no single attractor. Size tracks the psi2 the loop carries (psi2 total x fraction near ring):
  R 6 floor  870 -> 4.6;  R 8  1285 -> 5.7;  ellipse  1445 -> 6.1.  R ~ Q^0.55, Q/(pi R^2) = 13.1, 12.6, 12.4.
Three points, Q imposed by the seed (seed psi2 scales with seed size) and changed by shedding. Signpost only.
Reading: the loop is labelled by two counts, winding N and carried psi2 Q (as in vorton theory); the "floor" is the
R 6 seed's Q after shedding, not a universal minimum.
Next: test Q directly: same R 6 / R 8 seeds with psi2 amplitude scaled (new flag), check R vs Q at fixed N, and Q at fixed R across N.
CORRECTION (same day): the Q/(pi R^2) ~ const reading is withdrawn. Range was too narrow (Q < 2x, R 4.6-6.1, loops only
1.5-2 xi across, so area / tube volume / core indistinguishable). Earlier larger loops break it: R 10 (Q ~1600, R ~9.4)
and R 14 (Q ~2600, psi2 0.96, R ~12) sit at Q/area ~5.8 and do not shrink to the area bound. What survives: small loops
shed until they fit; large loops keep their psi2 and settle near the seed. A real test needs R 5-20 and Q varied > 4x (n 72-96).

## Counted, not shaped (Philip: no triangles, no circles)
psi2 near ring Q per core cell (|psi1|^2 < 0.3, a count): R 6 floor 0.46, R 8 0.49, ellipse 0.47, R 10 0.45, N 2 R 6 0.49,
R 14 0.40 (the one that never shed: under capacity). Shape, size (core 1857-6545 cells) and N drop out: a per-cell ceiling ~0.47-0.49.
Ceiling value likely set by imposed g2, n2 (psi2 density scale ~1); produced: loops shed to it, geometry irrelevant. Core threshold is a choice.
Test next: vary g2 / n2 (does the ceiling move with them?), seed under (keeps) and over (sheds to ceiling) capacity.

## Capacity tests (pair/cap_*.log; N 4, R 8, s 1, t 250, 3 threads; vorton.py gained --a2 seed scale and a Q-per-core-cell readout)
t 150-250 means; reference R 8 (a2 1, g2 0.5, n2 1): Q/cell 0.48, psi2 near ring 0.80, centroid distance 6.15.
- under (a2 0.6, seed Q/cell 0.24): breaks up (core 536 cells, psi2 near ring 0.29). Too little psi2 cannot hold N 4 open.
- over (a2 1.4, seed Q/cell 1.30): sheds to 0.82 like the others but ends at Q/cell 0.60 (not 0.48), loop larger (6.8, core 4160).
- n2 0.5: breaks up / erratic (core 907, psi2 near ring 0.48).
- g2 0.25 (same density scale): Q/cell 0.58, smaller loop (5.3).
Per-cell ceiling NOT supported: Q/cell moves with the load (0.48 -> 0.60 at 2x) and with g2. The earlier 0.45-0.49 agreement is
imposed: every seed had the same seed density (a2 1, n2 1: 0.665 per core cell) and every loop sheds ~20 %, giving ~0.5.
What survives: a lower bound (too little psi2 -> collapse at N 4); above it the loop keeps ~80 % of what it is given and its size grows with it.

## Can light make the psi2-carrying loop? (pair/collide2.py, collide2.log; n 32, s 1, numba 6 threads, 15 min)
psi1 background n0 0.2 (q 0.3, g 1); psi2 tuned to condense only where psi1 is depleted (g2 2.5, n2 0.2, g12 5: bulk mu2 -0.5,
core +0.5), started as a faint uniform 1e-3 sqrt(n2) (imposed); head-on circular packets, opposite/same hand, amp 1.5/2/3; q2 0, +-0.3; t 80.
- psi1 loops form as before (amp 2: brief; amp 3: hundreds to thousands of vortex plaquettes), identical for every q2.
- psi2 never grows (max |psi2|^2 ~0 n2, none in the cores, no psi2 winding). q2 changes nothing.
Reason (structural, not a parameter choice): real-time dynamics conserves the psi2 count (global phase symmetry; psi2 total was constant
in every vorton log). A core is a well psi2 can fall into, not a source. Light can move psi2, never make it. So the loop's second circulation
is a conserved count supplied by context, like charge as a count. With 2e-7 per site there was nothing to gather.
Next: a dilute psi2 background (e.g. 0.02-0.1 n2, uniform) as the context: do collision loops gather it, does it wind along them
(with q2 != 0 an E field along the core can drive a current, Witten's mechanism), and do they then outlive the q2 = 0 control?

## Dilute psi2 background (pair/collide2_eps0.15.log, collide2_eps0.3.log: background 0.02 / 0.09 n2; q2 0, 0.3; opposite, amp 2, 3; t 80)
Inconclusive, for a model reason: g12^2 = 25 > g g2 = 2.5, so psi1/psi2 are strongly immiscible. The strong repulsion that confines psi2
to cores also makes any uniform psi2 background demix: once the packets perturb it, psi2 clumps into droplets (max |psi2|^2 0.4 n2 at
0.02 background, 1.5-1.9 n2 at 0.09). The droplets push psi1 out, so the "psi2 in psi1-depleted sites" readout (Qc 300-540 at 0.09) and
the psi2 winding count (v2 to 30 000-107 000, phase undefined between droplets) measure droplets, not loops.
psi1 loops: amp 3 counts like the control (~1000-2000); amp 2 at 0.09 with q2 0.3 shows scattered psi1 vortices late (24-540) where the
control has ~0, but droplets carved into psi1 (and charged ones dragging A) can make those, so not attributable to loops.
Next: a miscible but still core-confining set (g12^2 < g g2 and g12 n0 > g2 n2, e.g. g12 1.5, g2 2.5, n2 0.08: bulk mu2 -0.1, core +0.2)
so the background stays uniform; or look at the droplets themselves (does a psi1 ring wrap them = a self-made vorton?).

## Miscible set (pair/collide2_mix_eps0.5.log, _eps0.9.log, _ctrl.log: g12 1.5, g2 2.5, n2 0.08; bulk mu2 -0.1, core +0.2; background 0.25 / 0.81 n2)
Controls: no light (amp 0) or weak light (amp 1): nothing happens, background stays uniform (max 0.81 n2), for q2 0 and 0.3.
- Light still gathers psi2 into clumps (max 1.1-4.8 n2), fewer than the immiscible set (v2 hundreds-thousands, not 10^4-10^5).
- Neutral psi2 gathers strongly into psi1-depleted sites (Qc up to ~600 at amp 3); charged psi2 (q2 0.3) ~5-10x less (Qc 2-130):
  moving charge costs field energy (Gauss), so the charged background is stiffer.
- amp 2 (near the old net-0 threshold 1.63): psi1 vortex plaquettes appear and recur to t 80 only with charged psi2 (0.81 n2:
  128-332 at most samples after t 20; 0.25 n2: occasional 68-288); neutral psi2 at the same amp: none. amp 3: ~1000-2000 for all.
Reading: a charged psi2 background changes what a sub-threshold collision leaves behind (recurring loops instead of none). Not yet shown:
that these are the same loops persisting, or that psi2 winds along them (no along-core psi2 phase measure yet).
Next: save states for amp 2, q2 0.3, 0.81 n2; track loops (connected vortex plaquettes) and measure the psi2 phase advance along each core.

## Loop tracking (pair/loops.py on pair/states/*.npz, loops.log; miscible set, background 0.81 n2, opposite, t every 5)
Loops = connected psi1 vortex plaquettes; N2 = gauge-invariant psi2 phase advance along the loop / 2 pi (density weighted, tangent from
the loop plane; crude for non-flat loops).
- Loops come in mirror pairs (same size, R, Q2; N2 equal and opposite): the opposite-hand collision is mirror symmetric, and so are its loops.
- q2 0.3, amp 2 (the "recurring" case): one mirror pair of small loops, R 0.6-2.3 (xi 2.24: core-sized, not resolved rings), Q2 3-33,
  N2 within +-0.15; vanishes and reappears (t 50-55, 65). Recurrence at core size, not a persisting loaded loop.
- amp 3 (q2 0.3 and 0): pairs R 2-5, Q2 40-670 (neutral psi2 loads more), N2 fractional and changing sign over time (max |N2| 0.68
  at t 40, back to ~0.1 by t 45). No integer psi2 winding locks in.
Verdict at this scale (n 32, loops 1-2 xi): no self-made vorton. Light makes mirror loop pairs, psi2 from the context gathers on them and
flows along them transiently (fractional, both senses), but nothing locks it into a whole winding. Locking would need a phase slip with
psi2 dense enough in the core to carry a phase; loops here are too small and short-lived. Larger box and lambda would be needed to say more.

## Own flow rule, first filter (flow/: rule.py, filter.py, ring.py; Philip 12-11: design our own, no imported fields; rule is axiomatic)
One quantity: A on bonds = the substrate flow; B = C A its circulation on plaquettes; dA/dt = E. Site vectors: u from the 8 bonds
(exact for uniform flow), w from nearby plaquette circulations by least squares (exact for rigid rotation) (check_ops.py).
Candidates for "the flow carries its own rotation" (nonlinear self-transport, L = u x w at sites, projected to bonds):
- leak: dA/dt = E + g P(u_E x w). Energy change structural (same at dt .05 and .025), grows ~amp^2 (2.6e-2 at amp 1): REJECTED (not frictionless).
- adv: conserved-total form H = 1/2 Pi^2 + 1/2 B^2 + g Pi.M(A), M = P(u x w) (gradient checked by finite differences, check_grad.py).
  Frictionless (energy change dt^4-like, ratio ~32), photon limit: deviation from linear ~ amp (2.7e-2 at 0.01, 0.27 at 0.1) -> 0.
  Uncapped it blows up at amp 1: H = 1/2 E^2 + 1/2 B^2 - 1/2 g^2 |M|^2 is unbounded below (self-transport = hidden self-focusing).
  With a regional saturating cap (|L| -> L / sqrt(1 + |L|^2 / cap^2), cap 0.1): stable to amp 10, still conserving (filter_cap.log). SURVIVES stage 1.
Stage 2 running: ring of flow circling a core (R 6, core 1.5), untwisted vs twisted (flow along the ring too = linked), lin vs adv, amp 0.3/1/3.

## Ring test (flow/ring_lin.log, ring_adv.log; n 32, R 6, core 1.5, released at rest, t 30)
Linear control: 90 % of the rotation leaves the ring by t 5 at every amp, twisted or not (radiation at c), helicity halves then holds.
adv (g 1, cap 0.1): indistinguishable from linear at amp 0.3; amp 1-3 differ only late and slightly (rotation within 3 of the centroid
0.12-0.17 vs 0.04 at t 30, but the centroid has moved to R ~11.5 = box scale, i.e. radiation filling the box). Twist changes nothing.
Why: (1) the cap bounds the self-transport at g x cap while the linear restoring grows with amp, so the capped rule is LEAST nonlinear
at large amp; (2) released at rest (Pi = 0) the self-transport exerts no force at all (it acts through Pi), so the start is a linear
ring that radiates before the nonlinearity matters.
Structural note: steady self-feeding states need dA/dt = 0 with Pi = -g M (flow without change), i.e. critical points of
V_eff(A) = 1/2 |B|^2 - 1/2 g^2 |M(A)|^2 (capped). A static ring with Pi = 0 cannot be one (same as linear: none localized).
Next: search V_eff critical points from the ring seed (gradient flow / SCF), scanning g and cap so |L| ~ cap where |B| matters;
if a localized critical point exists, start real time from it (Pi = -g M) and check it holds without radiating.

## Steady self-feeding search (flow/steady.py, steady_scan.log, solve.py, solve_amp5*.log)
Steady = dA/dt 0 with Pi = -g M: critical points of V = 1/2|B|^2 - 1/2 g^2|M|^2. Uncapped, only g x amp matters.
- Balance scan at the ring seed: untwisted ring: self-transport pull has the restoring force's shape (cos 0.92), strengths cross at
  g x amp ~5. Twisted: cos 0.38 (worse shape match).
- Minimising |dV/dA|^2 from the untwisted seed (amp 5, g 1, no cap, n 32): residual 1.8e-2 of start after 2400 iterations, still falling;
  scaling balance |B|^2 = 2|M|^2 holds (15656 vs 15722). The state is LOCALISED: a flat ring, rotation^2 99 % within |z| < 4, 98 % within
  r < 12 (box half-width 16), 67 % at rho 6-9 (widened from R 6). Not box-filling.
Caveat: uncapped V scales as A^2 vs A^4, so any such point is a saddle along amplitude (Derrick-like), and |B|^2 and |M|^2 both scale as
size^1 in 3D, so size is not fixed by this rule (cap would set the floor). Real time from it decides.

## Real time from the steady ring (flow/hold.log, hold_control.log; g 1, no cap, dt 0.02)
Converged further (residual 6.4e-3 of start, |B|^2 15737 vs 2|M|^2 15750; ring at R ~8.7, flat).
- From the steady ring: unchanged to t 8 (rotation^2 overlap with start 0.999, kept 0.97), dA/dt grows exponentially from the
  residual (|E|/|A| 5e-3, 1e-2, 2e-2, 4.7e-2, 0.13, 0.36, 1.5 every 2: rate ~0.45, doubling ~1.5), then blows up at t ~15 (no cap).
- Control (the unbalanced ring seed at the same amp): overlap 0.73 at t 2, 0.15 at t 4, blows up by t 6.
So a self-feeding stationary ring exists in this rule and holds ~3x longer than the unbalanced ring, then the expected amplitude
instability (saddle) runs to collapse. With a cap, V along amplitude should have a second, stable point (the cap turns -|M|^2 into a
constant, B^2 wins again): the instability may end there instead of blowing up. Running: cap 24 and 60 (max |L| in the ring 12), t 60.

## Capped hold (flow/hold_cap24.log, hold_cap60.log; cap 2x / 5x the ring's max |L| 12, t 60, dt 0.02)
No blow-up, but the ring leaves its start (overlap 0.7-0.8 at t 8, 0.15-0.2 at t 16) and spreads to box scale (rotation within
|z|<4, r<12: 0.09 by t 30-60, centroid R ~12.3). NOT trustworthy past t ~16: energy change -1e-5 at t 16 grows to -1.1 (cap 24) and
-31 (cap 60) of the start, i.e. the integrator fails once the instability makes the flow steep (dt too large / stiff). Also the start was
not stationary for the capped rule (the cap already changes M by ~10 % at |L| 12: |E|/|A| 0.2-0.35 by t 4).
Status of the flow rule: frictionless, photon limit, no monopoles; a localised steady self-feeding ring exists (uncapped) and holds
~3x the unbalanced ring before the amplitude instability; whether the cap gives a stable end state is open.
Next: (1) solve the stationary state WITH the cap in V (and look for the second, larger-amplitude point the cap should create);
(2) real time at dt 0.005-0.01 with the energy check as gate (stop reading once energy change > 1e-4); (3) then size vs cap (floor?).

## Capped steady states (flow/solve_cap24_x*.log, cap24_x*.npy; hold_cap24_A/B.log at dt 0.005)
cap 24, searches from the uncapped ring x1, x2, x3:
- A (from x1 and x2, same state): R 9.7, |B|^2 18.5k, V 4290, max |L| 0.7 cap.
- B (from x3): R 8.7, |B|^2 22.9k, V 5044, max |L| 0.77 cap: the second (larger amplitude) point.
Real time, dt 0.005, energy change < 2.3e-5 throughout (trustworthy to t 40):
- Both hold unchanged to t ~10, then dA/dt grows exponentially from the solver residual (same rate as uncapped, doubling ~1.6),
  the ring breaks up (B shrinks to R 7.5 first) and its rotation spreads to box scale by t ~30 (kept 0.05-0.08). No blow-up.
So the cap stops collapse but does not make a stable state: every steady self-feeding ring found is a saddle; lifetime ~ log(1/residual)
/ growth rate, not intrinsic. Both states sit still (z ~0): a ring held in place by Pi = -g M.
Thought for next: fluid vortex rings are never at rest, they self-propel; a steady self-feeding ring may only exist as a TRAVELLING
state A(x - v t) (frame moving with the ring), which these lab-frame searches exclude. Next: search travelling states (add -v.grad to
the stationarity condition) and compare stability; or a twisted (linked) travelling ring.

## Axial flip (Philip 12-11: the feeding may incur a y axial flip, like a charge build-up / release; flow/parity.py, flip.py, flip_B.log)
Mirror z -> -z about the ring plane (polar-vector map on bonds, centred on the ring): every steady ring found (seed, uncapped, cap A/B)
is purely mirror-ODD: the flipped ring is exactly -A, the same ring with the feed through the hole reversed; V(-A) = V(A), so each
ring is a degenerate +-pair (flip partners).
The growing instability is mixed: ~73 % mirror-even (swirl about the axis) + ~68 % odd. So the still, non-flipping ring is unstable
toward developing swirl.
Real time from cap B (t 40, dt 0.01; energy change < 1e-4 to t ~34, 6e-4 at t 40): NO flip. c = <A, A0>/|A0|^2 stays positive and grows
(1.05 at t 12, 8.6 at t 40); swirl share rises 0 -> 0.71 by t 18 then holds (even 0.72 / odd 0.69); |A| grows x79 while the rotation
radiates to box scale. The growth is flow with no circulation accumulating (A integrates E; such flow has no restoring force on the
lattice, but enters the self-transport through u): a free zero-mode ramp, not a release/reversal.
Open: a periodic flipping orbit (A(t + T/2) = -A(t)) may still exist but is not where the steady ring goes on its own; finding one needs
a shooting search. Also flagged: circulation-free flow is free here yet multiplies the self-transport (u in L = u x w), which lets it run
away; a candidate fix is building the self-transport from circulation alone (w-only), to filter next.

## Circulation-only self-transport (flow/rule.py kind "lamb2"; rule_v1.py = previous)
L = w x (curl w) at sites (curl w = W C P w), M = P(L h(L)); H = 1/2 Pi^2 + 1/2 B^2 + g Pi.M. Built from circulation only: adding any
circulation-free flow changes M by 2e-16 (adv: 1.09), so the free-flow runaway is removed. Gradient exact (check_grad.py lamb2).
Filter (filter_lamb2.log): frictionless (ratio 31.8), photon deviation 3.3e-4 at amp 0.01 (80x smaller than adv), stable uncapped to amp 3,
capped (1) to amp 10. Note: circularly polarised light is (nearly) Beltrami (curl w = k w), for which w x curl w = 0: the self-transport
vanishes for circular light and for force-free (relaxed spheromak) fields.
Balance at the ring seed (steady_scan_lamb2.log): untwisted cos 0.86, strengths cross at amp ~9; twisted cos 0.45.
Running: steady searches untwisted (amp 9) and twisted (amp 11).
Steady searches (solve_l2_*.log): both stall at residual ~1e-2. Twisted: compact ring R 6.7, rotation 96 % on the ring (|B|^2 75.3k);
untwisted: R 8.6, 72 % (|B|^2 54.7k). Real time uncapped (hold_l2_*.log, dt 0.005): both hold briefly then blow up (twisted by t ~6,
untwisted by t ~10; the uncapped V is unbounded below). Now: re-solve each with cap 100 (max |L| 62 / 48) and hold to t 40.
Capped (cap 100) re-solve + hold to t 40 at dt 0.005 (solve_l2_*_c100.log, hold_l2_*_c100.log; energy drift <= 2e-9):
- untwisted: solver converged properly (residual 8e-6, first true stationary state today), R 8.59, |B|^2 67.1k. Disturbance grows at
  rate ~0.29 (2.4x slower than adv) but LEVELS OFF at |E|/|A| ~0.11 by t 38; at t 40 overlap 0.983, kept 0.999, R 8.58. Ring intact.
- twisted (residual 1.7e-2): compact to t ~30 (kept 0.97, |E|/|A| saturates ~0.2), then loses shape: overlap 0.25, kept 0.40, R 8.4 at t 40.
Running: untwisted to t 120 (dt 0.01): steady wobble (bound) vs slow breakup; and re-solves at caps 50 / 200 (is the cap what holds it?).
Cap 200 (residual 1e-2 start, hold_l2_untw_c200.log): breaks up from t ~12, box scale by t 30 (confounded by the poor start).
Cap 100 to t 72 so far (hold_l2_untw_c100_long.log, dt 0.01, energy drift 1e-14): BOUNDED WOBBLE. |E|/|A| peaks ~0.10 at t ~40 then
falls back (0.03-0.05); overlap swings 0.98 <-> 0.997, kept 0.999, R 8.58-8.59 throughout. First ring of the flow rule that holds.
Running: kick tests on the cap-100 ring (amplitude x1.05, x0.95, 5 % bond noise; hold_kick_*.log, t 60): basin, or only the exact state?
Results (cap 100 untwisted ring):
- undisturbed to t 120: bounded wobble, overlap 0.998 / kept 0.999 / R 8.59 at t 120, |E|/|A| settling 0.10 -> 0.01.
- amplitude x1.05: holds to t 60 (overlap 0.99-0.998, kept 0.99), disturbance decays 0.23 -> 0.017: restored from above (the cap).
- amplitude x0.95: breaks up by t 12; later overlap revivals 0.74-0.84 with kept ~0.3 are periodic-box refocusing, not the ring.
- 5 % bond noise: holds to t ~36, then breaks up (kept 0.55, R 10.4 at t 60).
Philip 12-11: tolerating a disturbance needs a restorative pressure. Reading: the cap is the only restoring pressure and acts only against
growth; on the weak side and for shape noise nothing pushes back; the empty box (A = 0 outside) supplies none. Next: same ring in a
non-empty background (several levels) -- design of a background that imposes no direction is the open question.

## Ring in a background (flow/hold.py --bath, --bath-only; ring = cap-100 untwisted at x0.95, the case that breaks up in empty space)
Background = smoothed random flow (80 diffusion sweeps of white noise, seed 7), no preferred direction, circulation energy = level x ring's.
Levels 0.02 / 0.1 / 0.3 (hold_bath*_x0.95.log, bath-only baseline hold_bath0.1_only.log: kept ~0.09, core ~0.001):
breakup delayed, not prevented. kept at t 12: empty 0.28, 0.02 -> 0.35, 0.1 -> 0.59, 0.3 -> 0.47 (0.56 at t 16); all ~0.2 by t 28-40.
BUT these backgrounds are dilute where the ring is: the ring's circulation sits in 0.7 % of the box, so level 0.3 is ~0.2 % of the ring's
local density. And in this rule pressure exists only through the nonlinear self-transport, which a weak background barely engages.
Running: levels 3 / 10 / 30 (30 ~ a quarter of the ring's local density) + bath-only 30 baseline (does a dense background self-organise?).
Dense levels 3 / 10 / 30 (hold_bath{3,10,30}_x0.95.log, energy drift <= 1.5e-6), "core" = rotation on the ring's own core sites / start:
- the ring GATHERS background rotation: kept (inside |z|<4, r<12) rises from the background-diluted start (0.28 / 0.16 / 0.12) to a
  peak 0.80 (t 32) / 0.80 (t 20) / 0.59 (t 12-16), R contracting toward the ring (~9); core rotation grows x6 / x12 / x12.
- then it over-feeds and breaks up: kept 0.51 / 0.12 / 0.10 at t 40. Denser background = earlier peak, earlier breakup.
- background alone at 30 (hold_bath30_only.log): no ring forms (kept ~0.13), but from t ~24 rotation concentrates (core region x6.7,
  centroid z drifting +3): the dense background self-focuses on its own.
Reading: in this rule a dense context is not a passive pressure; it is active (self-focusing) and the ring is a seed it accretes onto.
No restoring balance found at these levels (level 3 held longest: kept > 0.7 for t 20-32).
Running: background 30 alone to t 80 with states saved every 10 (states/bath30_t*.npy): what does the self-focusing make?
Philip 12-11: a dense but structureless background is ontologically odd: density IS structure; structureless = raw vacuum. So the
random bath is a sea of small structures (and noise-like), and the results above are structure-structure interaction (accretion,
over-feeding), not background pressure. Context options: vacuum = the rule's uniform state (inert in lamb2: uniform flow has curl 0,
uniform rotation has curl w = 0, both give zero self-transport); other structures (neighbours / embedding disturbance); or structure
much finer than the ring, which at ring scale is a medium and belongs in the coarse rule as a property (the cap is one such).
Philip 12-11: vacuum is like swimming in a puddle: only so much capacitance (the floor), so charge needs proximal particles that act as
batteries. Test (flow/pair.py, pair_same.log / pair_flip.log): the weakened ring (x0.95, the one that breaks up alone) at z -6 with a full
partner ring 12 above, same orientation or flipped (-A); does the weak ring draw from the partner and hold?
Philip 12-11: the Casimir effect indicates the vacuum floor (imperfect: on Earth, among charge carriers, in its magnetic field). Note for
the rule: its vacuum A = 0 is an absolute zero (no floor, no capacitance) -- the floor is not in the flow rule yet.
Philip 12-11: Maxwell's displacement current (added for the capacitor gap) -- eps0 is the vacuum's capacitance; making it finite /
field-dependent is a change of medium, i.e. refraction. Candidate rule change: local stiffness (index) depends on the stored displacement
and saturates (the floor). Signposts: Kerr self-focusing collapses (= our uncapped rule), saturable index gives stable self-trapped
structures (Chiao 1964; Vakhitov-Kolokolov). Confinement by refraction (a structure raises the local index and traps its own waves) is a
different mechanism from the present self-transport (advection) rule.
Philip 12-11: "charge has to build before it can jump": capacity floor -> threshold transfer (store until full, then jump a count). Ties
to the doc's threshold gate (only diffusion-shaped versions tested so far) and the earlier build-up/release idea. Discrete-level rule
(counts, gate); its coarse form would be the saturating stiffness above.
Background 30 alone to t 80 (hold_bath30_only_long.log, states/bath30_t*.npy, energy drift 1e-5): rotation concentrates from t ~24,
then plateaus from t ~48 (rotation on the ring-core region ~9-10x the ring's own, kept ~0.10, centroid back to z ~0): it settles into
concentrated structure(s), not a ring. Not yet analysed (what / how many / do they persist).
Philip 12-11: is the gap's displacement current contextual (medium-dependent), like light? Yes in the standard picture: D = eps0 E + P,
so in a dielectric part of it is bound charge moving (proximal carriers); Faraday 1837 (capacitance depends on the gap material);
Lifshitz 1956 generalises Casimir to media; Munday, Capasso, Parsegian 2009 (Nature): the Casimir-Lifshitz force between gold and silica
turns REPULSIVE in bromobenzene. Only eps0 dE/dt (the vacuum part) is taken as fixed.
Philip 12-11: context is key, same for Cherenkov (emission only where v > c/n of the medium; it is the medium's polarisation that radiates; none in vacuum; field-filled vacuum predicted to act as a medium: QED vacuum birefringence, PVLAS searches).
Philip 12-11: the Cherenkov glow is offloading; vacuum has fewer offloading paths. For the rule: its linear vacuum accepts any wave of any amplitude, i.e. it is an ideal receiver, so rings leak away (every breakup today was radiation into it). A vacuum that accepts offload only past a threshold (build before jump) would block small losses: the weak-side restoring the ring lacked could be 'nowhere to go' rather than a push back.
Philip 12-11: distant entanglement can't be ruled out as an offloading path either (tension canal to a distant receiver, within finite reach). Signpost: Wheeler-Feynman absorber theory (1945): emission happens only to the extent absorbers exist to take it. So offload paths = local medium + reachable receivers; a lone structure in an empty box has neither, yet the rule lets it radiate freely.
Philip 12-11: or it is encoded in the total ensemble: like planets 'know' where the sun is (the local field), light from any point has a local preferred least-resistance offload path and just follows it (Fermat / Huygens: global least time from local steps). Rule reading: the medium's local fill state encodes all receivers; a site that reaches threshold passes to the neighbour with most spare capacity. That is a concrete discrete gate rule: capacity field + threshold + least-resistance transfer.
Philip 12-11: the cell size gradient basically indicates a sink. So the capacity / index field of the gate rule is the substrate's own cell size (no new variable): c = hop per switch makes cell size the local index, refraction and offload both follow the size gradient into the depression (gravity, lensing, and the least-resistance offload path as one thing). Gate rule to build: threshold transfer down the cell-size gradient.
Philip 12-11: Earth's nightside reconnection (solar wind) seems to want to ground to the poles. Signposts: field-aligned (Birkeland) currents close through the conducting ionosphere in the auroral ovals (~65-75 deg, where field lines converge); parallel conductivity >> perpendicular, so the path along field lines is the least-resistance one; aurora = the offload glow at the ground point; geomagnetically induced currents literally reach the ground. Substorms are load/unload: growth phase ~1 h storing in the tail, then sudden onset (build before jump).
Philip 12-11: space has comparatively no capacitance. Reading: vacuum can't store an offload, only pass it on (transparent conduit), so energy travels until it reaches something that can store it (ionosphere, ground, matter) -- that's why it grounds. The flow rule's vacuum is the reverse (linear, absorbs any amount as outgoing waves that never land anywhere except the periodic box).
Philip 12-11: Earth is a sink, but dynamic; energy is forever, so the sink is only temporal (Earth may not last either). For the tests: 'does the ring persist' is a timescale question (hold time vs exchange / offload time in its context), not yes/no.

## Partner rings (flow/pair.py; pair_same.log, pair_flip.log, pair_*_abs.log, weak_osc.py / weak_osc_x0.95.log)
Weak ring (x0.95) at z -6, full partner at z +6 (same or flipped), cap 100, t 40, energy drift 2e-10.
- First t 8 identical with and without a partner (lower-half rotation 0.64 / 0.09 / 0.16 of start at t 2 / 4 / 8 in both): the partner
  plays no role in the weak ring's release. (The ring-share "kept"/"overlap" ratios used earlier hid this: the x0.95 ring's absolute
  rotation drops to 9 % by t 4 even alone.)
- The weak ring does not just disperse: its flow swings through zero toward the FLIPPED ring: c = <A, A0>/|A0|^2 goes +1 -> 0 (t 5.8)
  -> -0.44 (t 9-10) -> -0.11 (t 16), rotation mostly radiated (|CA|^2 0.06-0.15 of start). A damped release with partial reversal --
  the build/release + flip picture, but losing most of its energy to the vacuum on the way.
- The partner then receives that radiation: same-orientation partner core rises to 1.45 (t 16), then breaks up (0.17 at t 24, ~0 by
  t 36); flipped partner degrades from t 12 (0.6-0.7 for t 16-28), then breaks up (0.11 at t 32). The receiver is overfed/disturbed,
  not a stabilising battery -- consistent with the rule's vacuum carrying everything as waves.

# Handover summary (moved from agent.md, 2026-12-16)

## A-8. 2026-12-11 (notes `exp/2026/12/11/status.md`; pair code `exp/2026/12/11/pair/`, own rule `exp/2026/12/11/flow/`)

Pair/vorton line (imported stand-in: psi1 = GL / abelian Higgs, psi2 = Witten superconducting-string current) -- PAUSED:
- Basin to t 600: R 8 circle settles round at 5.72 +- 0.13; ellipse keeps a slowly damping shape oscillation (mean ~6.1). No single
  attractor. Capacity (Philip: loop capacity bounded by geometry, not tangential): Q per core cell ~0.45-0.6 is imposed by the seed;
  only a lower bound (a2 0.6 / n2 0.5 break up); size grows with load. Memory project_loop_charge_capacity_bound.
- Collisions (collide2.py, loops.py): light can't create psi2 (count conserved); immiscible background demixes; miscible charged
  background at amp 2-3 gives transient mirror loop pairs, fractional psi2 winding (<= 0.68, flips sign), nothing locks in.

Own rule (Philip: design our own, avoid importing; an automaton has no reason beyond "it does"). flow/rule.py, one quantity:
A on bonds = substrate flow, B = C A circulation; H = 1/2 Pi^2 + 1/2 B^2 + g Pi.M(A), M = P(L h(|L|)), cap h = 1/sqrt(1+|L|^2/cap^2).
- kind "adv" (L = u x w): frictionless, photon limit, but circulation-free flow (free on the lattice) multiplies L and runs away.
- kind "lamb2" (L = w x curl w, circulation only; adding any gradient flow changes M by 2e-16): frictionless, photon deviation
  3e-4 at amp 0.01, stable uncapped to amp 3. Zero for circularly polarised light / force-free fields.
- Steady self-feeding rings (solve.py: minimise |grad V|^2, V = 1/2|B|^2 - 1/2|M|^2): every one is purely mirror-odd (flipped
  ring = -A: flip pairs). Uncapped all are amplitude saddles (blow up). lamb2 cap 100 untwisted: converged (resid 8e-6), R 8.59;
  holds to t 120 as a bounded wobble; +5 % amplitude restored (the cap); -5 % releases by t ~4 and swings toward the flipped
  ring (c +1 -> -0.44 at t 10) while radiating ~90 % (damped build/release + partial flip); 5 % noise breaks up at t ~40.
- Context runs: random "background" bath delays breakup weakly, dense one is accreted then over-feeds (and self-focuses alone).
  Philip: a dense structureless background is incoherent (structureless = vacuum) -> bath runs are structure-structure, not context.
  Partner ring (pair.py): no effect on the weak ring's release; partner receives the radiation and is overfed (breaks up t 24-36).
- Diagnosis (with Philip, memories project_vacuum_puddle_particles_batteries, project_dense_background_is_structure): the rule's
  vacuum (A = 0, linear, eps fixed) is an ideal receiver and an absolute zero; real vacuum has little capacitance (puddle; Casimir,
  displacement current eps0 as signposts), offload needs receivers (Cherenkov is the medium's glow; Wheeler-Feynman; Earth as a
  temporal sink; magnetotail load/unload grounding at the poles), charge builds before it jumps, the path is local least
  resistance encoded in the ensemble, and the cell-size gradient indicates the sink. Persistence is a timescale, not yes/no.

### TODO (resume here)
0. Gate rule (discrete, counts): capacity from the substrate's own cell size (no new variable); a site stores until full, then
   jumps a fixed count down the cell-size gradient (least resistance); vacuum = conduit with ~no storage. Start as a small
   automaton: what does one store-and-jump pattern do; does a load/unload cycle (substorm-like) appear; then a two-node exchange.
1. Derive the coarse form from it (saturating stiffness / local index = refraction), not a picked saturation curve; then retest the
   lamb2 ring with that vacuum: does the -5 % ring keep its loss (nowhere to go) instead of radiating?
2. Unanalysed: flow/states/bath30_t*.npy (dense bath alone concentrates from t ~24, plateaus t ~48: what structures, how many).
3. Housekeeping: PR #12 (phlop one-timer fix) open on equilibrium; local `next` tree has the older phlop edits without the
   clang-format / <memory> fixes. agent.md TODO 0 of 12-10 (basin t 600) DONE 12-11.
