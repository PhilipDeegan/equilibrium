# 2026-12-01: coil reach and the packing-floor coil run longer

Scripts copied from `../../11/30/pitch/` (knot_cpp.py, turns_followed.py); new `reach.py`.

## (c) Reach of the single-strand 8-turn coil (`reach.py`, `reach_p8.log`, `reach_p8_t7000.log`)

`PYTHONPATH=/home/p/git/eq python3 -u reach.py knot_p8_Q1_S1_q1_a20_r60_xi3.9_m0.8_R125_z0_wxi_rc 0.8
/home/p/git/eq/exp/2026/11/30/pitch/state 0 1000 3000 7000 13000` (~6 s per state). Per cell: distance d to the
nearest core cell (rho < 0.25), density departure 1 - rho, phase-flow speed |grad theta| (least squares over the 14
neighbours); 400k random cells nearer the coil than the sponge (r_in 93.7), binned in d. Reachable d <= ~55 only
(above/below the torus and in the hole; outer side has ~13 cells to the sponge).

| d (cells) | 4.9 | 8.9 | 14.4 | 22.4 | 32.9 | 46.8 |
|---|---|---|---|---|---|---|
| 1 - rho, t 0 (seed) | - | - | 0.053 | 0.026 | 0.013 | 0.007 |
| 1 - rho mean / mean abs, t 7000 | 0.26 | 0.075 | 0.010 / 0.045 | 0.029 / 0.039 | 0.045 / 0.052 | 0.060 / 0.076 |
| 1 - rho mean / mean abs, t 13000 | | | -0.002 / 0.043 | 0.005 / 0.024 | 0.006 / 0.022 | 0.006 / 0.020 |
| speed, t 0 | | | 0.057 | 0.035 | 0.030 | 0.028 |
| speed, t 13000 | | | 0.057 | 0.042 | 0.037 | 0.034 |

Reading:
- Two reaches. Density (the amplitude deformation): a static deficit only to d ~ 3 xi (~12 cells); beyond it the
  departure averages to ~0 and the residual 2-8 % swings both ways (t 1000, 7000 vs 13000): waves the coil sheds as it
  breathes, absorbed at the sponge, not a standing tail. Phase flow (the circulation / drag): falls slowly,
  ~ d^-0.5 to -0.7, and is still 0.034 at d 47 (60 % of its d 14 value): no end inside the box.
- The flow field is set by the seed (solid-angle phase) and persists unchanged to 13000: the coil keeps its long
  circulation reach. d < r0 = 60 throughout, so this is the near field; a closed loop's far-field 1/d^3 needs a
  box several r0 wide. The sponge (r_in 93.7) bounds what can be seen; reach here is a lower bound.

## (a) The packing-floor coil run longer: p 8, Qt 1, S 1 resumed 13000 -> 30000 (6 threads, 59 min)

`knot_p8_Q1_S1_resume13k.log`, `turns_p8_resume.log`; resumed from `../../11/30/pitch/state/.../state_t13000.npz`.
Inner turn spacing 2 pi (r0 - a) / 8 = 31.4 = 8.05 xi: at the packing floor.

| t (k) | 13 | 14 | 16 | 18 | 20 | 22 | 24 | 26 | 28 | 30 |
|---|---|---|---|---|---|---|---|---|---|---|
| probe centre-circle winding | 8 | 6 | 6 | 2 | 4 | 2 | 2 | 4 | 4 | 4 |
| followed centre line | 8 | 8 | 8 | 6 | 4 | 6 | 6 | 4 | 4 | 4 |
| min rho on centre line | 0.14 | 0.03 | 0.02 | 0.51 | 0.23 | 0.17 | 0.02 | 0.27 | 0.09 | 0.65 |

Meridional count -1 throughout (still one pass). Turns go two at a time, through core zeros, and the count settles
at 4 (both measures, 26k-30k; probe 4 from 24.5k). Centre line elongates 1.2 -> ~1.4 (radius 43-66).
Same as 10-02 N 8 (6 at 14-19k, 4 at 20k) and the 10-05 N 30 (-> 4-6 turn ring). At the packing floor a single
strand relaxes to fewer turns (inner spacing 63 = 16 xi at 4) instead of holding 8; 13k was not long enough to see it.
Open: is 4 an end state on this torus (run to ~45k), and does a coil seeded with 4 hold from the start.

## Is the 4-turn end state a lattice artefact? Torus axis along [111] (`knot_axis.py --axis 111`)

`knot_axis.py` = knot_cpp.py with `--axis 111`: seed and every diagnostic in a torus frame whose axis is the lattice
[111] (3-fold, no 4-fold); recentre by the body vector (A_C/2)(1,1,1) (length 1, exact; checked); pos.npy saved in the
torus frame so turns_followed.py / reach.py work unchanged; probe harmonics k = 2, 3, 4, 6, 8. p 8, same torus, 30000
ticks (stopped at 15k by a full /home, t 15000 save truncated; resumed from 14000: `knot_p8_ax111.log`,
`knot_p8_ax111_resume14k.log`, `turns_p8_ax111.log`).

| t (k) | 8 | 12 | 13 | 14 | 16 | 17-30 |
|---|---|---|---|---|---|---|
| probe winding, z axis (above) | 8 | 8 | 8 | 6 | 6 | 2-4, settles 4 (24.5-30k) |
| probe winding, [111] axis | 8 | 7 | 6 | 4 (5/4/3) | 4 | **3** throughout 17-30k |
| followed centre line, [111] | 7 (dip) | 8 | | 5 | 5 | 3/4 flicker, 3 at 30k |

Dominant toroidal undulation of the coil at the end: z axis k4 (z amplitude 11.2 at 28k, k2 8.0, k8 1.2); [111] axis
k3 (14-16 from 16k to 30k, next k6 / k8 ~3-10). Odd counts (7, 5, 3) appear only on [111]; on z turns went in pairs.

Reading: the end-state turn count follows the lattice's rotational symmetry about the torus axis (4-fold -> 4,
3-fold -> 3), and the coil locks its undulation to it. The relaxed count is a lattice artefact, not a property of the
coil (Philip's suspicion; the lattice, not a continuum-circle preference). What is not an artefact here: losing turns
at the packing floor (both axes start at ~12-14k), one pass kept throughout. Earlier "N 8 -> 4", "N 30 -> 4-6 ring"
(all z axis) carry the same caveat.

## States (12-01)
All state_t*.npz under exp/2026/11/29-12/01/pitch/state deleted after the results above were written (Philip). Kept for
continuation: the two single-strand p8 runs at t 30000 (z axis and [111]) with their pos.npy, in
`/mkn/bk/dst/2026/12/01/pitch/<name>/` (resume with `--resume .../state_t30000.npz`; the [111] one needs
knot_axis.py --axis 111). Seeds at t 0 are deterministic and can be regenerated.
