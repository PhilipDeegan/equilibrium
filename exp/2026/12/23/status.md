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

## Point to point (p2p.py, runs/p2p_d48.log): the route region between two sites, by reciprocity
Box 160^3 (centred, [-n, n)), A x -24, B x +24 (d 48), steady drive on one y link, period 24 steps -> lambda 8.29 (A's
phase beyond B); lock-in over 4 periods before any wrap; M = sum_links psi_A psi_B (Born sensitivity at B to a scatterer).
First Fresnel zone half-width (phase advance pi off the axis, xz plane) vs the ellipsoid (foci A, B, a = (d + lambda/2)/2)
and straight cones with the same middle width:
| s from A | 4 | 8 | 12 | 16 | 20 | 24 | 28 | 32 | 36 | 40 | 44 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| lattice | 6.86 | 8.26 | 9.18 | 9.81 | 10.15 | 10.24 | 10.12 | 9.74 | 9.09 | 8.16 | 6.78 |
| ellipsoid | 6.54 | 8.05 | 9.05 | 9.70 | 10.07 | 10.19 | 10.07 | 9.70 | 9.05 | 8.05 | 6.54 |
| cones | 1.70 | 3.40 | 5.09 | 6.79 | 8.49 | 10.19 | 8.49 | 6.79 | 5.09 | 3.40 | 1.70 |
Lattice = ellipsoid to .5 % mid, 3-5 % next to the ends (source near field); symmetric A <-> B to .1. Cones excluded.
(Rows at and beyond A, B are not the zone: the axis reference itself advances there.)
Reading: the route region between two events is the curved spindle (Fresnel ellipsoid), width sqrt(lambda s (d - s) / d),
rounded at the tips (opening ~ sqrt(s), no cone angle at the events). The microscope's straight double cone needs the
aperture / lens: it is the lens that turns the spindle into cones, with the angle the aperture's. On the substrate,
for lambda >= 4 cells, the route uncertainty is exactly wave optics; Kelvin cell diamonds do not show.

## Aperture (p2p.py --R; pair_screen: sites zeroed every step, 2 thick at x = 0, -1; runs/p2p_d48_R*.log)
Hole radius R in the mid-plane, A, B at -+24 (L = 24 to the hole), lambda 8.3. Phase-zone half-width / |M| half-max
half-width (2-unit grid) at s from A:
| s | 4 | 8 | 12 | 16 | 20 | 28 | 32 | 36 | 40 | 44 |
|---|---|---|---|---|---|---|---|---|---|---|
| no screen | 6.9/10 | 8.3/14 | 9.2/18 | 9.8/20 | 10.2/22 | 10.1/22 | 9.7/20 | 9.1/18 | 8.2/12 | 6.8/8 |
| R 4 | 6.5/8 | 7.3/10 | 7.5/10 | 7.2/8 | 6.2/4 | 6.2/4 | 6.8/6 | 7.2/10 | 7.1/10 | 6.3/8 |
| R 8 | 6.7/6 | 8.0/8 | 9.1/6 | 9.8/4 | 10.0/6 | 10.3/8 | 10.1/4 | 8.9/6 | 7.7/6 | 6.4/6 |
| R 20 | 8.0/10 | 8.8/24 | 8.7/22 | 9.7/4 | 11.0/18 | 11.0/20 | 9.9/4 | 8.3/22 | 8.8/24 | 7.9/8 |
Not clean: the zeroed screen reflects (A's wavelength beyond B reads 8.3 -> 9.0 at R 4: standing waves), and |M| is
noisy with interference. Readable: R 4 (hole ~ lambda) pinches the region at the hole (|M| 4 there, 8-10 at the ends:
an hourglass, waist at the hole = the hole re-radiating as a point, not cones from A); R 20 (> zone width 10) leaves
the spindle about as it was.
Why no aperture-angle cones: cones with the aperture's angle are geometric, Fresnel number R^2 / (lambda L) >> 1, but then
the hole is wider than the first zone and does not constrain the routes; for R inside the zone (N_F < 1) the hole
diffracts (angle ~ lambda / R). Heisenberg's double cone at the aperture angle needs the LENS: it re-phases all routes
through the aperture so they arrive together (many Fresnel zones in phase). Without one the outer zones cancel.
Next: absorbing (graded) screen; transmitted angular spread vs R across N_F .2..4 (diffraction lambda / R -> geometric
R / L crossover); a lens = local stiffness in the pair step (the field-to-cell coupling item: refraction from structure).

## Aperture angle (aperture.py, runs/aperture_L48.log): absorbing screen (pair_screen: p, C scaled each step,
sin^2 ramp to .5 over |x| <= 4, hole r < R undamped), y-link point source at L 48, lambda 8.29; theta50 = angle holding
half the transmitted power (angular spectrum on the plane x 8):
| R | N_F | lattice | Kirchhoff (scalar, thin) | diffraction 1.6/(kR) | geometric atan(R/L) (/sqrt 2) |
|---|---|---|---|---|---|
| none | - | 28.5 | 46.1 | | |
| 6 | .09 | 23.9 | 20.3 | 20.2 | 7.1 (5.0) |
| 9 | .20 | 15.0 | 12.7 | 13.4 | 10.6 (7.5) |
| 14 | .49 | 9.4 | 9.4 | 8.6 | 16.3 (11.5) |
| 20 | 1.0 | 10.8 | 12.7 | 6.1 | 22.6 (16.0) |
| 28 | 2.0 | 15.3 | 18.4 | 4.3 | 30.3 (21.4) |
| 40 | 4.0 | 22.2 | 25.3 | 3.0 | 39.8 (28.1) |
The crossover: below N_F ~ .5 the spread falls as lambda / R (diffraction), above it grows with the aperture's angle,
minimum at N_F ~ .5 (9.4 deg, lattice = Kirchhoff). Lattice 2-4 deg under Kirchhoff at large R and 28.5 vs 46 with no
screen: the source is a y dipole (no radiation along y) where Kirchhoff is scalar and isotropic; both sit under the
uniform-cone half power (intensity falls across the hole: 1/r^2, obliquity, dipole). The screen no longer reflects
visibly (smooth trend). Reading: above N_F ~ 1 the passed light's directions are the aperture's cone (the momentum
side of the microscope, dp ~ (h / lambda) sin eps); the position side (dx ~ lambda / (2 sin eps)) needs the lens.

## Lens (pair_eps: per-link inertia eps / Edn, p += curlT C / (2 W eps), energy eps W p^2; epscheck.py, lens.py)
eps check (plane pulse lambda 16): eps 1 bit-exact vs unset; eps 4 speed .1678, eps 2.25 .2280 vs 1/sqrt(eps) x the
free .350: .175 / .233, the shortfall = lattice dispersion at the shorter inside wavelength (8: .957); books 1 +- 6e-7.
Index n = sqrt(eps) exactly up to dispersion.
Lens: GRIN slab |x| <= T/2, n(r) = n0 - r^2 / (2 f T) for r < R, absorbing outside r >= R, absorbing borders (16, box
160^3), y-link source at -L, lock-in on the y link. First try (L 40, T 16, period 36, lambda 12.6, R 16: lens N_F ~ 1):
no focus, axial intensity falls from the lens (low-N_F focal shift onto the lens).
L 48, T 24, f 24, period 24 (lambda 8.29), runs/lens_L48.log:
| R | n0 | focus x (geometric 48) | sin eps at the image | spot FWHM z / y | FWHM sin eps / lambda z / y |
|---|---|---|---|---|---|
| 16 | 1.22 | 22 | .588 | 6.38 / 7.15 | .452 / .507 |
| 24 | 1.50 | 36 | .555 | 6.50 / 7.34 | .435 / .491 |
| 32 | 1.89 | 42 | .606 | 5.96 / 6.78 | .435 / .495 |
(sin eps from the found focus; the log's lambda column, from the axial phase, is spoilt by the Gouy phase near the focus.)
The focus moves out toward the geometric image as N_F grows (focal shift). The spot is FWHM = .44 (across the
polarisation) and .49-.51 (along it) x lambda / sin eps at every R: Airy .514, Heisenberg's lambda / (2 sin eps) = .5;
the along/across split is the high-aperture vector elongation along the polarisation. Caveat: the focal shift kept
sin eps within .555-.606, so this fixes the constant, not yet the 1 / sin eps scaling. Next: a wider range of sin eps
at high N_F (bigger box or fixed lens with a stop, focus re-found), and Delta x Delta p together on one run.

## Fixed lens + stop (lensstop.py, runs/lensstop_L48.log): R 32 lens, stop Ra in front, source 33 from the stop
| stop | N_F stop | focus x | sin eps obj | dx obj (M = focus / L) sin / lambda z / y | image-side sin | image FWHM sin / lambda z / y | theta50 in, sin / sin eps |
|---|---|---|---|---|---|---|---|
| 8 | .23 | 16 | .236 | .74 / .71 | .447 | .47 / .45 | 16.2, 1.19 |
| 12 | .53 | 18 | .342 | .72 / .82 | .555 | .44 / .50 | 12.3, .63 |
| 16 | .94 | 30 | .436 | .59 / .65 | .471 | .40 / .44 | 12.7, .50 |
| 24 | 2.1 | 38 | .588 | .53 / .61 | .534 | .38 / .44 | 20.3, .59 |
| 32 | 3.7 | 42 | .696 | .57 / .65 | .606 | .44 / .50 | 26.3, .64 |
Slopes vs sin eps obj: dx -1.31 (z) -1.17 (y), sin theta50 +.47. Not the clean Heisenberg scaling: at these Fresnel
numbers (.2-3.7) the focus shifts onto the lens as the stop closes (16 -> 42), so the object-side magnification is not
an image's, and below N_F ~ .5 the entering spread is the stop's diffraction (sin theta50 / sin eps 1.19 at stop 8).
What holds at every stop: the spot is .38-.47 (across) / .44-.50 (along) x lambda / sin eps of the cone actually
converging on it (image side) -- the position side is the converging cone's, whatever sets that cone.
For the scaling: N_F >> 1, i.e. R ~ 100 at z ~ 100: 2D (thin z, z-link source radiating isotropically in the xy plane,
cylindrical lens), N_F to ~12 in 640^2 x 4 (~.4M sites).

## Microscope in 2D (lens2d.py, runs/lens2d_L200.log): thin z, z-link source at -200, slit stop Ra at x -40..-36
(4 before the lens face), cylindrical GRIN lens |x| <= 32, f 100, n0 1.78, lambda 8.29, box 480 x 320 x 4 (154k sites)
| stop | N_F | focus x | sin eps obj | dx obj sin / lambda | sin theta50 / sin eps |
|---|---|---|---|---|---|
| 15 | .17 | 38 | .091 | .664 | 1.14 |
| 20 | .29 | 60 | .121 | .598 | .64 |
| 25 | .46 | 102 | .151 | .516 | .34 |
| 30 | .66 | 114 | .180 | .517 | .43 |
| 40 | 1.2 | 156 | .237 | .479 | .44 |
| 50 | 1.8 | 190 | .292 | .453 | .53 |
| 60 | 2.7 | 194 | .344 | .445 | .53 |
| 80 | 4.7 | 190 | .438 | .436 | .53 |
| 100 | 7.4 | 190 | .521 | .482 | .50 |
From N_F ~ 2 on the focus stays at the image (190-194, geometric ~200) and both halves follow the aperture:
dx = .44-.48 lambda / sin eps (slit sinc^2 .443, Heisenberg .5), sin theta50 = .50-.53 sin eps (geometric .5);
slopes over stops 50-80: dx -1.10, sin theta50 +1.00 (with 100: -.92, +.90; the widest stop reaches the lens's
profile edge). Product dx sin(theta50) / lambda = .232-.242 at every N_F >= 1.8: dx dp = .24 h, constant.
Below N_F ~ 1: focal shift onto the lens (38 at stop 15) and the stop's diffraction (theta50 above the cone at 15).
Reading: on the substrate, Heisenberg's microscope comes out whole once the aperture is geometric: the position
uncertainty is lambda / (2 sin eps) of the cone the lens re-phases, the momentum spread that cone's, the product fixed.
The diamond (A -> lens base -> image) is the lens's; without the lens the route region is the Fresnel spindle.

## Absorption control (set_pair + pair_sink: created pairs removed at once, energy into sunk; runs/sink_Mq256_kc.log,
runs/nosink_Mq256_kc.log; r 4, 4:7, bq 1, Mq 256, kc). Far deficit (fraction of free out) and draw:
| ampf | y:y sink | y:y no sink | y:z sink | y:z no sink | y:y drawn |
|---|---|---|---|---|---|
| 10 | 8.21e-3 | 5.62e-2 | 1.32e-2 | 6.67e-2 | 1.64e-2 |
| 5 | 2.15e-3 | 7.07e-3 | 3.43e-3 | 1.08e-2 | 4.31e-3 |
| 2.5 | 6.53e-4 | 9.49e-4 | 1.00e-3 | 1.43e-3 | 1.29e-3 |
| 1.25 | 1.08e-4 | 1.10e-4 | 1.65e-4 | 1.74e-4 | 1.94e-4 |
Sink: slope 4.05 (y:y), 4.08 (y:z) over the whole range: creation alone is exactly A^4. Its deficit is .500 x the draw
at every amplitude (the far measure counts the p sector only, half a travelling pulse's energy): all drawn energy leaves
the light, none comes back. Books with sink 1 +- 4e-5 (no stranded kc residue: sites are emptied).
No sink: the created pairs' absorption is the rest: share of the deficit ~0 (1.25), 31 % (2.5), 70 % (5), 85 % (10);
it is what steepened the slope (4.99 / 4.87). Crossed / parallel for creation alone: 1.61, 1.59, 1.53, 1.53 (the 4:7
input through this meeting geometry).
Low amplitude: at ampf 1.25 the site solve places little of a release (unplaced .45 of the draw with sink, every release
at an empty site with V0 = 0); rest and far deficit still agree with the draw.

## Pair carrier, step 2: the current V alone in uniform fields (carrier.py; runs/carrier_Mq65536.log)
Periodic box 2 x 4^3, pairs seeded uniformly (ns 64 / site), no creation (free ceil, bq 0); uniform p from E
(p_i = A LV_i . e), uniform C from B (C_t = A NT_t . b, |b| = |e| / sqrt 8 so P^2 = 8 B^2 for the mixed cases):
E only, B only, E || B (G != 0, F = 0), E | B (F != 0, G = 0); A 100..800.
- B only: carrier energy K = 0 exactly; B is untouched (H constant, books 1 exactly). V does not see B at all.
- E present: plasma oscillation, the E energy goes into the current and back (Kmax ~ .96 of E's energy, the same at
  every A). Kmax ~ A^2.00 +- .01: linear, no fourth-order term (c_F = c_G = 0).
- E || B and E | B give identical K at every A: V cannot tell F from G even at second order. (Correction, same day:
  carrier.py had LV's axis links at length 1 and NT rows 4-7 negated; the E | B case then had site B = 0 and the
  uniform p was not curl-free. V's update has no B in it, so the conclusion stands; the rerun below uses the
  C++ tables: P = 64 A e, B = 8 A b.)
- Mq 1 at ns 64 is unstable (plasma frequency above the step's limit); Mq 4096 and 65536 agree.
Reading: the carrier is a cold free current driven by P alone, with no force from B: not spin 0 either (scalar QED's
7:1 comes from the carriers' orbital response to B). Any F/G ratio now comes only from the bank's input weights. A
carrier that derives one needs (a) a force from B on V (orbital) and (b) a moment coupled to B (spin), and (c) a
nonlinear response: here creation is the only nonlinearity.

## Pair carrier, step 3: a force from B on the current (pair_lorentz qB; carrier.py --qB; runs/carrier_qB2e5.log)
After each kick V turns about b = B / qB (B the site's triangle vector), implicit midpoint (Boris), |V| kept. A full
kick then a turn drifts (books 1.16 at A 100, qB 2e5; 7e2 at A 800): the kick is split, half / turn / half (only
when qB > 0, so the free path is bit-exact as before). Uniform fields, ns 64, Mq 65536, 800 steps, books 1 +- .5 %.
1 - Kbar / Kbar(qB 0) (carrier energy held back by the turn), A 100 .. 1600:
| case | site fields | A 400 | A 800 | A 1600 |
|---|---|---|---|---|
| E only | F > 0, G 0 | 0 | 0 | 0 |
| B only | F < 0, G 0 | (K 0) | | |
| E perp B, 2x B | F < 0, G 0 | .035 | .113 | .349 |
| E perp B null | F 0, G 0 | .017 | .029 | .117 |
| E par B, P^2 = 8 B^2 | F 0, G only | 0 | 0 | 0 |
(A 100-200 within the window's phase noise, +- .007.) This is the cold magnetised plasma: the turn holds the current
back along E by ~ wc^2 / (wp^2 + wc^2), wc ~ B_perp ~ A: an energy term ~ E^2 B_perp^2 at fourth order, saturating at
large A. Doubling B_perp: ~4x at A 800 (.113 / .029).
Reading: the carrier now tells geometries apart, but by E^2 B_perp^2 = E^2 B^2 - (E.B)^2, not by F and G: G only
(E || B) gives nothing, and a null field (F = G = 0, a lone plane wave's) gives a response. That is the response of
carriers at rest in the substrate's frame; EH's form depends on F and G alone (no frame), and a single plane wave
sees nothing. A frame-free F / G ratio cannot come from carriers at rest: it would come from what creation banks
(the bank is in F and G by construction, the weights are inputs), or from carriers with no rest state.

## 12-24: which combination the pairs pick, by outcome (Philip 12-24: no frames, only neighbours and cell counts)
### A lone pulse over a meeting's leftover pairs (lone.py; runs/lone_tq0.log, runs/lone_tq0.2.log)
y:y meeting (r 4, 4:7, bq 1, Mq 256, kc) leaves its pairs (ampf 10: 2.1e7 at 2568 sites; ampf 5: 1.3e6 at 1804),
90 % of them within 213-215 cells around the meeting point. They are placed (V 0) at the start of the rule under
one lone pulse (y or z), against the same pulse with none placed. Loss of far out:
| ampf | tq 0 | tq 0.2 |
|---|---|---|
| 10 | -2e-6 | 1.7e-5 |
| 5 | 2e-6 | -3e-6 |
y and z identical. The meeting itself lost 5.6e-2 (ampf 10), 85 % of it to its own created pairs: pairs that are
already there take ~1e-4 of that from a lone pulse crossing ~215 cells of them. Current K 1e-6 (tq 0) / 1.2e-4 (tq
0.2) of the pulse, given back as it leaves. Reading: the absorption is by pairs being made inside the field
(released at a site with V 0 part-way through the field's swing, so their current does not return the energy), not
by pairs being there; standing pairs answer a lone pulse's swing reversibly. Through |P x B|^2 the lone pulse is
at its largest, yet the outcome is EH's to 1e-5 here.
### Meetings with the force from B (bank.py --tq; runs/bank_tq0.2.log, runs/bank_tq1.log; tq 0: nosink_Mq256_kc.log)
qB fixed over each scan from the free y:y meeting's peak site B at ampf 10 (tq = turn per step there).
Far deficit (fraction of out), y:y / y:z, and crossed / parallel:
| ampf | tq 0 | tq 0.2 | tq 1 |
|---|---|---|---|
| 10 | 5.62e-2 / 6.67e-2, 1.19 | 2.91e-2 / 4.76e-2, 1.63 | 1.36e-2 / 4.95e-2, 3.65 |
| 5 | 7.07e-3 / 1.08e-2, 1.52 | 5.47e-3 / 8.84e-3, 1.62 | 3.29e-3 / 8.09e-3, 2.46 |
| 2.5 | 9.49e-4 / 1.43e-3, 1.51 | same as tq 0 | 8.96e-4 / 1.52e-3, 1.70 |
| 1.25 | 1.10e-4 / 1.74e-4, 1.59 | same | same |
(creation alone, sink: 1.53-1.61; EH counter-propagating 7 / 4 = 1.75.) The turn takes the created pairs'
absorption away mostly in parallel (y:y): at ampf 10 tq 1, 5.6e-2 -> 1.4e-2, slope 4.99 -> 4.27; crossed keeps it
(6.7e-2 -> 5.0e-2, slope 4.69). So crossed > parallel is kept and strengthened, overshooting 7:4 where absorption
dominates. Where a site's current is small the turn rounds to nothing (V t < 1/2: tq 0.2 at ampf <= 2.5 is bit-
identical to tq 0): the integer floor of the turn.
Open: why parallel (meeting sites with P and B both present but |P x B| varying over the standing pattern) loses
its absorption to the turn while crossed keeps it; whether the turn should round with a carried remainder like the
kicks.

### Integer turn (pair_lorentz qB int64): dV = 2 (2 qB v x B + (v x B) x B) / (4 qB^2 + B^2), exact i128, v and dV
in the kicks' fine unit (V + RV / 2 Qi Mq), carried in RV. Uniform fields (carrier.py, qB 2e5): 1 - Kbar / Kbar0
.036 / .115 / .349 at A 400 / 800 / 1600 (double turn .035 / .113 / .349). Meetings (Mq 256, tq 1; runs/floor_*):
ampf 10 y:y / y:z 1.372e-2 / 4.958e-2 (double 1.357e-2 / 4.954e-2); ampf 2.5 now turns (y:y -13 %, y:z +7 % vs
tq 0) where the double turn rounded to nothing. Books with the turn drift up 2-8e-4 (integer steps do not keep |V|).
### Resolution scan: low-amplitude meetings are not converged in Mq (runs/floor_Mq{1024,4096}_tq{0,1}.log)
Drawn energy (of free out), tq 0:
| | Mq 256 | Mq 1024 | Mq 4096 |
|---|---|---|---|
| ampf 2.5 y:y | 1.29e-3 | 1.00e-3 | 8.4e-4 |
| ampf 2.5 y:z | 2.01e-3 | 1.50e-3 | 1.32e-3 |
| ampf 1.25 y:y | 1.94e-4 | 1.83e-4 | 1.76e-4 |
| ampf 1.25 y:z | 3.4e-4 | 3.8e-5 | 1.1e-6 |
The banked total does not depend on Mq (only the leftover under one quantum per site, smaller at finer Mq), so the
draw should not fall. It does, and y:z at ampf 1.25 collapses (crossed / parallel 1.59 -> .19 -> .03). The A^4
slopes and low-amplitude ratios above (all Mq 256, down to ampf 1.25) are therefore not resolution-independent at
the low end; ampf 10 and 5 not yet checked at finer Mq. Suspect: the take, not the bank: a link is scaled by
min(sc[j], sc[jf]), so when both ends draw in one step only the larger take applies and the other end's quanta
(already debited from its bank) are lost; at fine Mq neighbours draw together far more often. To check directly.
### The take, as an energy debt (runs/take_Mq{256,4096}{_sink,}.log; bank w 4:7, bq 1, kc, tq 0)
Diagnosed (owed.py): the old take was an Rs p offset that cancelled when p changed sign, and min(sc) over a link's
two ends dropped one end's take. Now a site's quanta become a debt (Mq units); each update the site's 14 link ends,
largest W p^2 first, request one step of 2 toward zero where its exact cost W (p^2 - pc^2) - (p - pc) h / 2 is > 0
and fits the debt left; a link whose both ends request takes up to two steps, the cost split between the ends.
drawn / owed: 1.0000 at ampf 1.25 at every Mq; .945 (y:y) / .990 (y:z) at ampf 10 (one step per end per update
leaves debt unpaid). Sink (creation alone), interaction lost of out:
| ampf | Mq 256 y:y / y:z | Mq 4096 y:y / y:z | drawn ratio y:z / y:y (Mq 4096) |
|---|---|---|---|
| 10 | 6.79e-3 / 1.242e-2 | 6.79e-3 / 1.242e-2 | 1.82 |
| 5 | 1.804e-3 / 3.163e-3 | 1.806e-3 / 3.165e-3 | 1.74 |
| 2.5 | 4.53e-4 / 7.89e-4 | 4.55e-4 / 7.94e-4 | 1.75 |
| 1.25 | 9.79e-5 / 1.69e-4 | 1.18e-4 / 1.95e-4 | 1.76 |
Slopes 4.04 / 4.06 (Mq 256), 3.95 / 4.00 (Mq 4096). Converged in Mq to < .5 % at ampf >= 2.5, 20 % at 1.25 (was a
factor 300 in y:z). Deficit .50 x the draw at every amplitude and Mq. The draw ratio returns the bank's 7 : 4 (the
weights put in, so a consistency check of the take, which the old one failed at 1.53-1.61, not a result).
At ampf <= 2.5 almost no pair completes (sunk ~ 0): the draw stays owed in the banks (unplaced ~ .5 x drawn).
No sink (created pairs absorb), interaction lost of out:
| ampf | Mq 256 y:y / y:z | Mq 4096 y:y / y:z |
|---|---|---|
| 10 | 3.73e-2 / 4.78e-2 | 3.76e-2 / 4.93e-2 |
| 5 | 7.40e-3 / 1.28e-2 | 5.89e-3 / 1.20e-2 |
| 2.5 | 1.79e-3 / 2.93e-3 | 6.81e-4 / 1.28e-3 |
| 1.25 | 2.60e-4 / 4.15e-4 | 1.13e-4 / 1.93e-4 |
Slopes 4.35 / 4.27 (Mq 256), 4.83 / 4.72 (Mq 4096). The pairs' own absorption (no sink - sink) at Mq 4096:
3.1e-2 / 4.1e-3 / 2.3e-4 / ~0 from ampf 10 down; at Mq 256 it persists to 1.25 (1.6e-4): the carrier, not the take,
is now what depends on Mq at the low end. A lone pulse now loses 8.5e-5 at ampf 10 (Mq 4096; 1.1e-3 at Mq 256,
5.7e-7 under the old take): a finite pulse's F, G are not zero, and the debt pays what the old offset cancelled.
### A lone pulse's loss was where the bank read B (single.py; runs/single_sink.log, runs/centre_*.log)
A lone pulse lost 1.69e-4 / 8.5e-5 / 4.3e-5 of out at r 2 / 4 / 8 (ampf 10, Mq 4096, sink): ~ 1 / r, so the
substrate's sampling, not a cost of the pulse. P and B along a lone pulse fit as one profile shifted by .32 cells
(resid 1e-5, every r): the 12 triangles a site owns sit half a cell forward (B_z's centroid at (1/2, 1/2, 0)), and
the bank read p at n + 1 against C at n + 1/2 (-+ .18 cells by travel direction). Now (exact, x 6): P from the links'
both ends at n and n + 1; B from the 36 triangles the site is a vertex of (/ 3, centred on it); the turn takes the
same B averaged over n -+ 1/2. Lone pulse max |F| / (P^2 / 2): .136 / .068 / .034 -> .009 / .0023 / .0008 (r 2 / 4
/ 8, second order); singles lost 0 at every ampf and Mq (r 4). Uniform fields (carrier.py) unchanged. Meetings:
| ampf | sink Mq 256 y:y / y:z | sink Mq 4096 | no sink Mq 256 | no sink Mq 4096 |
|---|---|---|---|---|
| 10 | 6.82e-3 / 1.245e-2 | 6.82e-3 / 1.245e-2 | 3.78e-2 / 4.63e-2 | 3.72e-2 / 4.99e-2 |
| 5 | 1.81e-3 / 3.17e-3 | 1.81e-3 / 3.17e-3 | 7.28e-3 / 1.25e-2 | 6.02e-3 / 1.19e-2 |
| 2.5 | 4.48e-4 / 7.90e-4 | 4.55e-4 / 7.95e-4 | 1.79e-3 / 2.80e-3 | 6.73e-4 / 1.26e-3 |
| 1.25 | 9.81e-5 / 1.70e-4 | 1.23e-4 / 1.95e-4 | 2.83e-4 / 4.09e-4 | 1.21e-4 / 2.02e-4 |
Slopes: sink 4.04 / 4.06 (Mq 256), 3.94 / 4.00 (4096); no sink 4.32 / 4.26, 4.80 / 4.71. Within ~1 % of the take
runs: the meeting's F, G come from the crossing, not the offset; only the lone pulses' spurious part is gone.
Cost: a step ~2x (an extra pass, 36 triangles per site).
### The low end's Mq dependence was the release, not the kicks (runs/made_*.log)
A release made max(1, floor(E Mq / e0)) quanta whenever a step drew E > 0; the debt take pays a banked quantum over
many updates, so one banked quantum made many cheap ones (rest capped by each update's E): created / banked 1.03 /
14.6 (Mq 256, ampf 10 / 2.5), .95 / 2.27 (Mq 4096). Now a site's pairs are exactly the quanta its bank releases (nq),
made at release; their rest is owed (ro) and paid from the drawn energy as it arrives: created / banked 1.00 at
every Mq and ampf, rest / drawn .50-.52. Sink runs bit-identical (the extra pairs were removed before acting).
No sink, interaction lost of out (y:y / y:z):
| ampf | Mq 256 | Mq 4096 |
|---|---|---|
| 10 | 3.62e-2 / 4.92e-2 | 3.73e-2 / 5.08e-2 |
| 5 | 5.77e-3 / 1.13e-2 | 5.72e-3 / 1.20e-2 |
| 2.5 | 5.84e-4 / 1.20e-3 | 6.08e-4 / 1.20e-3 |
| 1.25 | 9.8e-5 / 1.72e-4 | 1.23e-4 / 1.95e-4 |
Slopes 4.89 / 4.77 (Mq 256), 4.80 / 4.74 (4096), were 4.32 / 4.26 vs 4.80 / 4.71. The pairs' own absorption (no sink
- sink) ~3.0e-2 / 3.9e-3 / 1.4e-4 / ~0 at ampf 10 / 5 / 2.5 / 1.25 at both Mq. The remaining 20 % at ampf 1.25 is in
creation itself (sink 9.8e-5 vs 1.23e-4). The steeper no-sink slope (~A^4.8) is the created pairs' absorption, not
resolution.

### V's resolution S (bank.py / lone.py / persite.py --S; runs/S4_*.log, Mq 4096; S 100 runs: turn2_*, lone2_*, persite_*)
The turn's books drifted (1.007 at ampf 2.5 y:z tq 1) from dbdb45f on: the debt take leaves |V| ~10 units of 1/S at
S 100, so the current rounds. Not the turn (reverting its B changed nothing). ampf 2.5 y:z, current K at the end (books):
| S | tq 0 | tq 1 |
|---|---|---|
| 100 | 4.8e-4 (.99966) | 8.6e-3 (1.0073) |
| 1e3 | 1.10e-3 | 1.29e-3 (1.0004) |
| 1e4 | 1.17e-3 (1.000008) | 8.2e-4 (1.00003) |
| 1e5 | 1.20e-3 (1.000003) | 7.95e-4 (1.000005) |
S 1e4, no sink, interaction lost of out y:y / y:z (books within 1e-4 everywhere; no overflow at ampf 10):
| ampf | tq 0 | tq 0.2 | tq 1 | sink |
|---|---|---|---|---|
| 10 | 3.61e-2 / 4.83e-2 | 2.96e-2 / 4.85e-2 | 2.10e-2 / 5.57e-2 | 6.82e-3 / 1.25e-2 |
| 5 | 6.16e-3 / 1.21e-2 | 5.69e-3 / 1.15e-2 | 4.40e-3 / 1.02e-2 | 1.81e-3 / 3.17e-3 |
| 2.5 | 8.23e-4 / 1.58e-3 | 7.83e-4 / 1.56e-3 | 6.62e-4 / 1.21e-3 | 4.55e-4 / 7.95e-4 |
| 1.25 | 1.45e-4 / 2.39e-4 | 1.50e-4 / 2.35e-4 | 1.45e-4 / 2.24e-4 | 1.23e-4 / 1.95e-4 |
Slopes 4.68 / 4.59 (tq 0), 4.57 / 4.60 (0.2), 4.43 / 4.69 (1); sink 3.94 / 4.00, identical to S 100 (no carrier).
At S 100 the no-sink ampf 1.25 rows equalled the sink's (1.230e-4): the current rounded to nothing there, so "the
remaining 20 % at ampf 1.25 is in creation" (above) was S. At S 1e4 the pairs' own absorption (no sink - sink, tq 0)
is 2.9e-2 / 4.4e-3 / 3.7e-4 / 2.2e-5 y:y, 3.6e-2 / 8.9e-3 / 7.9e-4 / 4.4e-5 y:z; from 2.5 to 1.25 it falls x16.7,
as the pairs made do (x16.2). The parallel / crossed split from B survives at ampf 10 (tq 1: 2.10e-2 / 5.57e-2) and
fades below.
Lone pulse over a meeting's leftover pairs: loss 5.4e-8 / 2.7e-6 (tq 0, ampf 10 / 5), 9.6e-6 / 2.0e-6 (tq 0.2), 0
made: still transparent.
Per site (persite.py, r 4, w = V.P / S per site and step, against features weighted by the site's pairs): sum w /
absorbed .88-1.18. P^2 alone gives R^2 .86-.95 at y:y; at y:z P^2 ~ 8 B^2 so the features coincide. Adding a fourth-
order term to P^2 gains <= .05 with a sign that changes between runs. As at S 100: per site the absorption is the
current's linear response to P; the A^4.6 comes from how many pairs are made, not from what each pair answers to.
