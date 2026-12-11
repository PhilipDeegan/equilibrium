# Deterministic cavity: Poisson -> GOE -> GUE on the Kelvin lattice

`python3 -u cavity.py` (2 min) -> `cavity.png`, `run.log`. No random numbers anywhere.

A wave on the Kelvin lattice (H = minus the 14-neighbour hop, all hops equal) in a box of 13 x 14.3 x 15.7 cells
(sites with 0 < x < L kept; hard walls, a reference idealisation). The chaotic cavity is the same box with a sphere
of radius 4.2 cut out off-centre at (5.1, 6.4, 8.3) (Sinai-like; no symmetry left, lattice included). The field is
uniform, direction (0.31, 0.57, 0.76), entering as a phase on each hop (symmetric gauge). Levels from the lowest 3-40%
of the spectrum (long waves). <r> = mean of min/max of consecutive spacings (needs no unfolding; Atas et al. 2013).

| case | sites | levels | flux quanta | \<r\> | spacing var | P(s < 0.1) |
|---|---|---|---|---|---|---|
| cubic box | 2520 | 933 | 0 | 0.413 | 0.81 | 0.061 |
| Kelvin box | 5432 | 2010 | 0 | 0.392 | 0.94 | 0.079 |
| Kelvin Sinai | 4809 | 1779 | 0 | 0.532 | 0.277 | 0.0084 |
| Kelvin Sinai | | | 0.10 | 0.590 | 0.203 | 0.0017 |
| Kelvin Sinai | | | 0.33 | 0.596 | 0.186 | 0.0011 |
| Kelvin Sinai | | | 0.98 | 0.610 | 0.173 | 0 |
| Kelvin Sinai | | | 3.3 | 0.605 | 0.170 | 0.0006 |
| Kelvin box + field | 5432 | 2010 | 3.3 | 0.517 | 0.354 | 0.014 |
| reference | | | | Poisson 0.386 / GOE 0.531 / GUE 0.600 | 1 / 0.286 / 0.180 | 0.095 / 0.008 / 0.001 |

Statistical error on <r> about +-0.006.

- The box is Poisson: the lattice and the walls alone give no repulsion.
- The shape alone (an obstacle that makes the ray motion chaotic) gives GOE, to 0.001 in <r>.
- A uniform field turns it into GUE. A tenth of a flux quantum through the cavity already moves it most of the way.
- The box with a field is in between (0.517): the field alone makes an integrable shape partly chaotic, like
  hydrogen in a strong magnetic field.

So the lattice supports the statistics without having them: Poisson from regularity, GOE from the geometry of a
boundary, GUE from circulation (a phase around every loop, deterministic and uniform). It matches the ihara run, where
the same steps took random rewiring and random phases.
