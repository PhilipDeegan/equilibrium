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
