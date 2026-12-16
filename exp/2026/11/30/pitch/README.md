# Sanity check for the 11-29 pitch scan: knot_cpp.py as the October N 8 spring

`knot_cpp.py` / `turns_followed.py` copied from `../../29/pitch/`. One run, 8 threads, 35 min:

    PYTHONPATH=/home/p/git/eq python3 -u knot_cpp.py --p 8 --Qt 1 --S 1 --a 20 --r0 60 --R 125 --m 0.8 --xi 3.9 \
      --walk_xi --T 13000 --n_plot 13 --recentre 500 --threads 8

Result (`turns_p8_Q1_S1.log`): 8 turns along the followed centre line at every saved state t 0-13000; probe winding
centre circle -8, meridional -1 throughout; tube min rho on the centre line >= 0.14 (the 11-29 double-pass runs hit
0.00-0.09 at t 3000 when they lost their turns). Elongation 1.01 -> 1.18. Reproduces 10-02 N 8.

So the script is sound; the 11-29 turn loss belongs to the seeds that thread each meridian twice (7/2 and 9/2 knots,
4/1 two strands), not to iota and not to the copy.

## Discriminator: two strands at the N 8 spacing (p 3, Qt 1, S 2; 44.4 cells vs 44.1)

Same settings, `knot_p3_Q1_S2.log`, `turns_p3_Q1_S2.log`, 34 min. Followed centre line: 6 turns to t 2000, 2 at
3000, 0 from 4000 (min rho on it 0.00-0.01 at t 3000-4000); probe winding 6 to t 6000, 0 from 7000. Same timing as
the 11-29 double-pass coils.

| seed | passes through the cross-section | strand spacing | turns at t 3000 / 13000 |
|---|---|---|---|
| p8 Q1 S1 | 1 | 44.1 | 8 / 8 |
| p3 Q1 S2 | 2 | 44.4 | 2 / 0 |
| 11-29: 7/2, 9/2, 4/1 x2 | 2 | 35-41 | 0 / 0 |

Spacing is ruled out: at equal spacing, one pass holds and two passes lose their turns by t 3000-4000. On this torus
the double pass itself costs the turns, whatever iota (3, 3.5, 4, 4.5) or spacing. Not yet varied: a second pass with
more room (larger a or r0), or a double pass of a single knot vs two strands at matched spacing (both lose here).

## Double pass with more room: p 3, Qt 1, S 2 on a 1.5x torus (a 30, r0 90, R185, 34.5M cells, 20000 ticks, 155 min)

`knot_p3_Q1_S2_big.log`, `turns_p3_Q1_S2_big.log`. Probe winding 6 to t 15000, lost 15200-16000 as the probe's core
minimum hits 0.00-0.01; 0 afterwards (the core refills to 0.7-0.9, without the winding). Followed centre line: 6
turns to 14000 (flickers at 8000 / 10000 where the line passes through ~0 density), 0 from 15000. Meridional count
2 -> 0 already by 10000 while the 6 core turns held.

| torus | core at 0 (probe) | core winding lost (summary) | ratio |
|---|---|---|---|
| a 20, r0 60 | 4400-6800 | 7000 | 1 |
| a 30, r0 90 (x1.5) | 15200-16000 | 16000 | 2.3 ~ 1.5^2 |

More room only delays the loss, by about the square of the size (diffusive scaling), as the October bigger loops did.
In every run the winding goes only through a core zero (the phase can change only where the amplitude vanishes); the
single strand dips (0.20 at 3600) and refills, the double pass drains to zero and stays there long enough to unwind.
Scope: isolated coil, quiet uniform background (idealised; Philip: legitimate).
