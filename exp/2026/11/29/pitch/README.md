# Pitch scan: torus-knot spring coils (W7-X resonance lesson)

Question (Philip, after the Wendelstein discussion): does a wound structure lose its turns where its winding ratio
resonates with the system's own period? Here the only period is the lattice's (the walk has 180-deg symmetries about
z; cubic 4-fold). Every earlier spring seed (N 3-8 turns per circuit, `exp/2026/10/02/coil`) was an integer ratio,
the lowest order possible; at this spacing all held >= 13k ticks.

`knot_cpp.py` = `exp/2026/10/06/coil/spring_cpp.py` with the strand a (p, Qt) torus knot: theta_pol = (p/Qt) s,
s in [0, 2 pi Qt) (one closed strand, p and Qt coprime), plus wall time / ETA on each probe line. `scan.sh`: doubled
torus (r0 60, a 20, R125, 10.6M cells, m 0.8, true xi 3.9, co-moving), 13000 ticks, 3 / 3 / 2 threads:

| run | iota | strands | perpendicular spacing | expected windings (centre circle / meridional) |
|---|---|---|---|---|
| p7 Q2 S1 | 3.5 | 1 knot | 40.9 | 7 / 2 |
| p9 Q2 S1 | 4.5 | 1 knot | 34.9 | 9 / 2 |
| p4 Q1 S2 | 4.0 | 2 parallel | 37.7 | 8 / 2 |

Prediction (resonance): iota 4 (lowest order, commensurate with the lattice 2- and 4-fold) loses turns first; 7/2 and
9/2 couple only through the 14th / 18th harmonic. Not single-variable: iota and spacing differ a little between runs.

Turns: `turns_followed.py <name> 0.8 $PWD/state <t...>` (unchanged from 10-03; counts along the followed tube centre
line, robust to elongation; t = 0 gives -7 and -8 as seeded). States every 1000 ticks in `state/<name>/`.

## Result (13000 ticks, wall 63 / 63 / 85 min)

Turns along the followed centre line (`turns_<run>.log`) and the centre-circle winding of the probe (`knot_*.log`):

| run | followed turns t 0 / 1000 / 2000 / 3000 | probe winding lost (centre circle) | meridional | t 13000 |
|---|---|---|---|---|
| p7 Q2 S1 (iota 3.5) | 7 / 7 / 7 / **0** | 7 -> 4 at t 6000, 0 at 6500 | 2 -> 1 at 6000 | 0 / 0 |
| p9 Q2 S1 (iota 4.5) | 9 / 9 / 9 / **0** | 9 -> 6 at 4000, 3-4 to 6000, 0 at 6500 | 2 -> 1 at 5500 | 0 (probe -3) / 0 |
| p4 Q1 S2 (iota 4, 2 strands) | 8 / 8 / 8 / **0** | 8 -> 4 at 4500, 0 at 6500 | 2 -> 1 at 5500 | 0 / 0 |
| 10-02 N 8 S1 (iota 8, same torus) | 8 to t 11000+ (6 at 14-19k, `../../../10/02/coil`) | held | 1 | - |

The followed tube pinches at t ~3000 in all three (min rho on the centre line 0.00-0.09), the probe follows later
(t 4000-6500). Elongation stays small (1.04-1.19); torus centre radius steady (~61-67).

Reading:
- **No iota dependence**: 7/2, 9/2 and 4/1 lose their turns at the same time (2000-3000). The resonance prediction
  (iota 4 first) is not supported.
- **What separates them from the October seeds is the meridional count**: all three thread each meridian twice
  (Qt S = 2); every earlier seed threaded it once and held. Spacing is not it: inner-equator spacing 2 pi (r0 - a) / p
  is 35.9 (p7), 27.9 (p9), 31.4 (p4 S2) vs 31.4 for the N 8 that held.
- With one strand, a non-integer iota needs Qt >= 2, so iota and meridional count cannot be separated in this seed
  family. On this lattice the bounded, held structure is one strand once round the meridian; a second pass (knot or
  parallel strand) reconnects with the first.
- Not yet checked: knot_cpp.py at Qt 1, S 1 reproducing the October N 8 (the code path is identical to spring_cpp.py
  there, so expected).
