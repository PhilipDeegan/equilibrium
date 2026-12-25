# 2026-12-01

## Coil reach and the packing-floor coil (pitch/, README has tables)
- Reach (p8 states, 11-30): density departure static only to ~3 xi; beyond, waves that average to 0. Phase flow
  (circulation / drag) falls slowly (~d^-0.6), still 60 % at d 47 of its d 14 value, set by the seed and kept to
  13k; no end inside the box (sponge r_in 94, near field only).
- p8 at the packing floor (8.05 xi) resumed 13k -> 30k: loses turns in pairs through core zeros, settles at 4 turns
  (26-30k), one pass throughout. Matches the October N 8 and N 30. Open: is 4 an end state; does a 4-turn seed hold.
- Torus axis along [111] (3-fold): the same p8 coil settles at 3 turns (17-30k) with a k3 undulation; on z (4-fold)
  it settled at 4 with k4. The relaxed turn count is a lattice artefact. Turn loss at the floor (~12-14k) is not.
- /home filled (113 GB of states); pruned to cited states (85 GB free). /bk moved to /mkn/bk: large saves go to
  /mkn/bk/dst from now on.

# Handover summary (moved from agent.md, 2026-12-16)

## A-3. 2026-12-01 (notes: `exp/2026/12/01/status.md`, `exp/2026/12/01/pitch/README.md`)

- Reach (p8 coil): density departure static only to ~3 xi; phase flow (circulation) falls ~d^-0.6 with no end in
  the box (near field only, sponge r_in 94).
- p8 at the packing floor run to 30k: sheds turns, settles at 4 on the z axis, at 3 with the torus axis on [111]
  (`knot_axis.py --axis 111`): relaxed turn counts are lattice artefacts; turn loss at the floor and one-pass
  survival are not.
- Disk: /home filled with states (Philip: watch it). States deleted after documenting; the two p8 finals (t 30000)
  are in /mkn/bk/dst/2026/12/01/pitch. /bk moved to /mkn/bk: large saves go to /mkn/bk/dst.
