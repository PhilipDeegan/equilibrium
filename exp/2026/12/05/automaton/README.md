# Kelvin face automaton: conceptual start

Question: is there a local state-machine rule on binary Kelvin faces that needs no global clock?

Substrate: BCC cells, 14 faces each (8 hex at (±1,±1,±1), 6 square at (±2,0,0)..), each face on/off, shared by two cells.
Rule: a cell fires by mapping its 14-face config c -> R(c).

Survivor filters, cheapest first; a failure is never extended:
1. by construction: R commutes with O_h (48 orientations) and conserves the on-count (Gauss-type count).
   554 orbits, 548 868 single-orbit moves, rule space ~10^1237.
2. quick: one-shot order independence (diamond) R_A R_B = R_B R_A for adjacent A, B on 64 sampled neighbour configs per direction.
3. exhaustive: all 14 directions x 8192 neighbour configs (A in the moved orbit; covers every case by symmetry).
4. pairs of survivors (not reached).

`python3 -u kelvin_rules.py > single_orbit.log` (114 s, 1 core)

| filter | killed | left |
|---|---|---|
| 2 quick | 511 102 | 37 766 |
| 3 exhaustive | 37 766 | 0 |

Result: no single symmetric, count-conserving cell move is order independent.

Why, on the simplest case (one on-face, move it to the opposite face): the face is shared by A and B; whichever fires first
pushes it to its own far side. The order picks the direction. An unsigned shared face has no direction, so a cell-local
rule takes it from the firing order: the global clock comes back as the sign.

Not shown: multi-orbit rules (moves could cover each other's failures) -> SAT/constraint search, not enumeration.

Open choices this forces:
- direction must live somewhere: in the pattern (exclusion / tangential), in history (previous context), or in the face
  (more than binary);
- the update unit may be the face (or face + its two cells), not the cell;
- weaker confluence: AB and BA reach the same state after further firings (joinable), not in one shot.
