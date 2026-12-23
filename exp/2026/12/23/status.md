# 2026-12-23

## Setup (this machine, GCC 14.2)
- mod, mod_lattice: `mkn build -dKOqp mod,mod_lattice -x mpi -g 0 -W 9 -t 4 -a "-Wno-error=strict-aliasing -Wno-interference-size"`
  (nanobind's trampoline.cpp and mkn.avx's lazy.hpp warn under -Werror). `mkn clean build ... -q` spun 15 min, no output.
- `/mkn/r/mkn/avx/master` (mkn cache) was 14 behind (no `Options::ALIGN`): fast-forwarded.
- damn `latest` from 636e217 "async clusters (#155)": `damn::mpi::copy` takes `std::vector<amr::ResourcePair>`, eq's
  kelvin/level.hpp passes names -> clusters.cpp fails. `tpp/damn` pinned detached at b7a013c. eq must follow (thread B).
- adaptive_lattice.hpp: `__int128` -> `i128` (`__extension__ typedef`), -pedantic error under GCC.

## Banked pair creation (set_pair bq; bank.py, runs/scan_r4_Mq*.log)
Graded onset in place of the invariant clip's threshold. Each site banks, exactly in integers,
Mq x 4 (wF F^2 + wG G^2) = Mq (wF (P^2 - 8 B^2)^2 + 32 wG (P.B)^2) per step; every Q4 = bq x 4 ceil^4 banked takes
e0 / Mq (one pair quantum) out of the site's link energy (p scaled by s, s^2 = 1 - k e0 / Mq / (m2 / 2)); the release
goes through the existing creation / rest / current path. In banked creation every release makes >= 1 pair quantum
(as Mq 1 already did). bq 0 bit-exact vs sitevec.py (cpppair.py). Mean draw independent of Mq, granularity 1 / Mq.
Setup: r 4, 4:7, bq 1, ceil fixed = free y:y meeting peak at ampf 10, amplitude scanned (Qd ~ ampf as pol.py).
Interaction lost (far-energy deficit beyond the singles', fraction of free out), Mq 256:
| ampf | y:y | y:z | pairs y:y | pairs y:z |
|---|---|---|---|---|
| 10 | 5.22e-2 | 6.34e-2 | 2.11e7 | 3.39e7 |
| 5 | 4.93e-3 | 7.05e-3 | 1.33e6 | 2.12e6 |
| 2.5 | 7.13e-4 | 1.08e-3 | 1.03e5 | 1.43e5 |
| 1.25 | 1.08e-4 | 1.65e-4 | 5124 | 5632 |
| .625 | 0 | 8.1e-6 | 0 | 72 |
Local slopes d ln / d ln A, Mq 256: pairs 3.99, 3.69, 4.33 (y:y), 4.00, 3.90, 4.66 (y:z) = A^4;
far deficit 5.40, 4.79, 4.73 (y:y), 5.17, 4.70, 4.72 (y:z) ~ A^4.7.
Mq 1: floor at one quantum per site per meeting (y:y nothing at ampf 2.5); Mq 16 moves it x2 in A (16^(1/4)), Mq 256
x4; Mq 16 vs 256 agree at ampf 2.5 (5.7e9 vs 5.3e9): converged above the floor. Singles lose ~0 (peak .13 of the meeting).
Reading: creation follows A^4 (the EH weak-field form) with no threshold beyond the 1 / Mq quantum. The far deficit is
steeper (~A^4.7): part of the drawn energy comes back as light on recombination, and that share depends on amplitude
(pair density). Crossed / parallel > 1 at weak field (pairs 1.4-1.6, deficit 1.4-1.5): the 4:7 input again.
Open: unplaced site-solve energy ("lost") 2-4e-3 of the books at ampf 5-10 for Mq > 1 (1.4e-4 at Mq 1), not from the
m = 0 case (>= 1 rule did not change it); books drift 1.5e-4 at ampf .625 with no creation (low-amplitude rounding,
pre-existing). Next: separate drawn vs re-emitted energy (rest + kinetic vs far deficit); r 8; source of lost at Mq > 1.

## Drawn vs held (set_pair kc; pair_drawn; runs/split_*.log, r 4 y:y Mq 256, fractions of free out)
| | ampf 10 | 10 kc | 2.5 | 2.5 kc |
|---|---|---|---|---|
| drawn (bank) | .0161 | .0161 | .00130 | .00129 |
| rest | .0080 | .0079 | .00060 | .00060 |
| current K (end) | .088 | .099 | .00008 | .00075 |
| unplaced | .0049 | 7e-6 | .00064 | 1.5e-5 |
| far deficit | .052 | .056 | .00071 | .00095 |
kc removes the unplaced energy at Mq > 1 (site-solve rounding of many small releases). kc books at ampf 2.5 .99975: the
carried residue (Re) at sites that never solve again is outside the books; count it.
The far deficit exceeds the draw x3 at ampf 10 and the current holds more than was drawn: created pairs keep taking
energy from the passing field (plasma response), ~ pairs x field^2 ~ A^6 on top of creation's A^4 -> the ~A^4.7 of
the deficit. Creation itself is A^4. Next: separate absorption (control without the field's push on created pairs,
or deficit counted only during the overlap); Re in the books.

## One hop (hop.py): a quantum on one link of the free pair field (ceil 1e18), Philip's cell diamond
Reading proposed (Philip): tips of the diamond = links, middle of the joined cone bases = maximum displacement; the Kelvin
cell (truncated octahedron = two pyramids base to base) is that shape.
Axis (square-face) link, step 1: the link empties completely: .857 into the triangles round it, .143 into the 8
diagonal (hex) links at 54.7 deg (arccos 1/sqrt 3) to its axis, nothing else. Step 2 the start link refills to .37.
Diagonal (hex) link, step 1: .27 stays, .55 triangles, .136 to the 6 axis links at 70.5 deg (arccos 1/3), .045 to
6 diagonal links at 54.7 deg.
The start link keeps ringing link <-> triangles (share .37 at step 10 for the axis link, irregular, several lines):
a lone link quantum is mostly the band-edge (cutoff) cycle, tip -> base -> tip in place, and leaks out slowly.
Energy within one cell (r <= 1), box 24^3: axis .93 (t 1) .74 (4) .49 (8) .29 (16) .04 (32); diagonal .63 .25 .18 .06;
rms radius late ~ .1 per step (slow band-edge group speed).
So: the link <-> loop exchange the diamond asks for exists for a lone quantum (unlike a travelling pulse, where
P^2 = 8 B^2 site by site); the per-hop opening is the Kelvin geometry's (54.7 / 70.5 deg), wide, and the same for any
lambda by construction (one link has no lambda). Next: many hops: a pulse narrow across its travel, width vs hops and
lambda (sqrt(lambda d) = Fresnel; lambda-independent = substrate diamonds).

## Many hops (beam.py, runs/beam_s8.log): pulse Gaussian across its travel, energy rms s0 8, free pair field
Box 320 x 160^2 (2.05M sites), pulse rms 1 lambda, right-moving half kept after 80 steps; speed .334 per step.
Fit s(x) = sqrt(w0^2 + (th (x - x0))^2) (rows before the x wrap):
| lambda | waist w0 at x | far angle th | Gaussian beam lambda / (4 pi w0) | ratio | th / lambda |
|---|---|---|---|---|---|
| 8 | 8.12 at -.6 | .0783 | .0784 | .999 | .00979 |
| 12 | 8.33 at 1.3 | .1207 | .1147 | 1.053 | .01006 |
| 16 | 8.90 at 7.5 | .1722 | .1430 | 1.20 | .01076 |
lambda 8: the Fresnel / Gaussian-beam law to .1 %, residual .003, no breathing. Spread ~ lambda (th / lambda flat to
10 %): wave optics, not a lambda-independent substrate diamond. lambda 16 worse: width reaches 27 in a 160 box (tails
wrap across) and books .9975 (coarse rounding at this amplitude?) -> rerun wider before reading the 20 %.
Reading: at lambda >= 4 cells the Kelvin cell's own hop (54.7 / 70.5 deg) is invisible in the beam; the microscope's
diamond (aperture angle ~ lambda / width) comes out as the wave's, i.e. the substrate reproduces Heisenberg's
dx dp ~ h from the route region alone. Cell-level structure can only show where lambda nears the cell (dispersion):
next lambda 4, 6; and the point-to-point diamond (source site -> absorber site, flux tube shape).
Follow-up (fitbeam.py; runs/beam_s8_short.log, beam_s8_l16wide.log, beam_s8_half.log):
| lambda | pulse rms | th / Gaussian | speed | s_y / s_z at x ~120 |
|---|---|---|---|---|
| 4 | 1 lambda | .832 | .297 | 8.66 / 9.26 |
| 6 | 1 lambda | .962 | .327 | 10.72 / 11.26 |
| 8 | 1 lambda | .999 | .335 | 13.07 / 13.51 |
| 16 (240 box) | 1 lambda | 1.215 | .320 | (books .9975) |
| 8 / 12 / 16 | .5 lambda | 1.078 / 1.086 / 1.079 | .334 / .336 / .332 | books 1 +- 1e-4 |
lambda 16 at 1 lambda pulse: not the wrap (same in a 240 box) but the launch: halves not separated at the 80-step cut
(energy drop .0025). Half-length pulses: clean books, ratio 1.08 at every lambda = the bandwidth: energy-weighted
<1/k^2> k0^2 = 1 + 3 (sk/k0)^2, sk/k0 = 1 / (sqrt 2 pi x pulse rms in lambda) -> sqrt = 1.073 (.5 lambda), 1.019 (1).
So lambda >= 8: Gaussian-beam diffraction exactly, th w0 = lambda / (4 pi) (dx dk = 1/2). lambda 4 (2 cells): 17 % less
spread, 11 % slower: lattice dispersion, the only place the cell shows. s_y < s_z (along the polarisation) 3-7 %:
vector diffraction at w0 ~ lambda, lattice share unchecked.
