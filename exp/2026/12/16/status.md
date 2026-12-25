# 2026-12-16

## Cell size wired into the walk (gradwalk/gradwalk.py; logs gradwalk/gw_ky*.log)
3D two-component BCC walk (D'Ariano-Perinotti hops, parity alternation), periodic 384 x 16 x 16, NO mass term. Per cell an L<->R
turn theta = |grad zeta| / 2 (half the log cell-size change crossed per tick), zeta = (1 - conf) ln(cell size); conf 1 = tick rate
scales with size (matched, zeta = 0 -> no coupling by construction). Packet: pure L, wavelength 8, Gaussian 24.
- Uniform vacuum: free, R created 0 exactly, norm exact; moves 1.000 cell/tick along x (normal), 0.614 with ky = 2pi/16 (oblique).
- Cell size x2 step, reflected share (as R) vs width:
  | width (wavelengths) | 0 | 0.12 | 0.25 | 0.5 | 1 | 2 |
  | normal | 0.059 | 9.2e-3 | 2.8e-4 | 7e-8 | 8e-12 | 3e-12 |
  | oblique | 0.093 | 1.6e-2 | 4.7e-4 | 1e-7 | 9e-8 | 3e-5 (end-of-box residue) |
  Sharp reflects (0.06-0.09 vs 1D face rule 0.111: the lattice gradient spreads a sharp step over 2 cells), smooth ~0; norm exact.
- Caveat (physics): massless two-component content is conformally invariant in the continuum: if size and tick change together
  (what gives the full lensing factor 2), a gradient produces no L<->R coupling. Coupling needs a mismatch (conf < 1). So the
  structure-scale gradient that makes mass and the far gradient that lenses cannot both be the matched kind.
- Refinement (Philip: smoothness is across many cells, like integrating under a curve): same physical step (width in wavelengths)
  at 8 / 16 / 32 cells per wavelength (logs gradwalk/gw_refine_lam*.log), reflected share as R:
  | width (wavelengths) | 8 | 16 | 32 | extrapolated |
  | 0.125 | 9.2e-3 | 1.79e-2 | 2.08e-2 | ~2.2e-2 |
  | 0.25 | 2.8e-4 | 5.4e-4 | 6.3e-4 | ~6.8e-4 |
  | 0.375 | 5.0e-6 | 9.6e-6 | 1.12e-5 | ~1.2e-5 |
  | 0.5 | 7.3e-8 | 1.40e-7 | 1.62e-7 | ~1.7e-7 |
  Successive differences shrink x~3 per doubling at every width (order ~1.6): converges to a resolution-free reflection that depends
  only on the physical width / wavelength. The coarse lattice under-reflects (~2x at 8 cells/wavelength). The 1-cell "sharp" step
  is not a physical object (it has no fixed physical width; it changes on every refinement).
- Continuum reference (gradwalk/cont.py, cont.log): same rule as coupled-mode ODE, dL/dt + dL/dx = i kap R, dR/dt - dR/dx = i kap L,
  kap = |d ln size/dx| / 2, averaged over the packet spectrum. Continuum vs lattice extrapolation: 0.125: 2.20e-2 vs ~2.2e-2;
  0.25: 6.93e-4 vs ~6.8e-4; 0.375: 1.31e-5 vs ~1.2e-5; 0.5: 2.11e-7 vs ~1.7e-7. Lattice relative error at 8/16/32 cells per
  wavelength: 0.58/0.19/0.05 (0.125, order 1.8 -> 1 % at ~80 cells/wavelength, ~10 across the gradient), 0.60/0.22/0.09 (0.25,
  order 1.3 -> ~170), 0.62/0.27/0.15 (0.375), 0.65/0.34/0.23 (0.5). Wide gradients: reflection is exponentially small and set by
  the packet's low-k tail, so the apparent order drops and the 1 % estimate there (~750 / ~10^4) is not a clean lattice number.
- CORRECTION (Philip: error or divergence?): an error, mine, in the reference. cont.py weighted R(k) by the packet's amplitude
  spectrum exp(-(k-k0)^2 sig^2 / 2) instead of its intensity spectrum exp(-(k-k0)^2 sig^2); wide gradients (reflection exponentially
  steep in k) are the most sensitive, hence the apparent falling order. Corrected (gradwalk/walk1d.py, walk1d.log: the same rule
  on an isolated 1D line, reproduces the 3D numbers to 4 digits since the walk moves this packet exactly at 1 cell/tick, omega = k):
  relative error at 8/16/32/64/128/256 cells per wavelength = 0.58 / 0.18 / 0.049 / 0.012 / 0.003 / 0.001 for EVERY width
  (0.125-0.5) and packet (sigma 3, 6): clean second order (x1/4 per doubling), 1 % at ~70 cells per wavelength, independent of
  how steep the gradient is. The 3D sigma 6 runs (gw_sig6_*) are contaminated by the periodic wrap (box too short for that
  packet): 2.18e-7 vs 1.45e-7; discard.

## Lens: rebound readouts (exp/2026/12/15/lens/lens.py + arrival time, frequency, gated back-plane; log 12/15/lens/lens_delay.log)
Philip: A emits, light goes around B, reaches C "as if B wasn't there" -- can we account for the rebound? inv profile, b 12, 80^3.
- Delay at detector (vs none): cap +1.287, inertia +1.278, both +2.828 -> both / one = 2.20 (same factor as the bending, 2.16-2.23).
  Straight-line prediction int (n - 1) dx / c: one 1.384, both 2.769 (both within 2 %; one 7 % short).
- Frequency: mean ratio 0.999 / 0.999 / 0.998 (the detector catches a slightly different slice of the pulse's spectrum); peak
  readout limited by record length. Static medium -> frequency conserved by construction: the speed / frequency "rebound" is
  automatic for A and C at the same depth; the bending and the delay are what remain.
- Gated back-plane dose (t > 52): excess +0.018 / +0.015 / +0.112 on 0.396: still contaminated (the source sits in the medium,
  its slowed backward emission crosses the plane later); not a reflection measure. Clean reflection still needs the source
  outside the medium.

## Three bodies A (emitter), B (middle), C (receiver) (lens.py --abc 0.25,0.25 --combine sum|max; logs abc/*.log)
Philip: bodies have a cell-gradient ridge between them, no known overlap. A at the source (x 7, beam line), C behind the detector
(x 73), m 0.25 each, B m 0.5 at the centre; both eps and mu. Depletion along the beam line shows the ridges (largest cells) at
x ~23 and ~59 in both combinations (sum: smooth saddles 0.088; max = partition by strongest depletion: kinked, 0.048 / 0.044).
| | bend shift | delay | frequency ratio |
| B only | -3.00 | +2.83 | 0.998 |
| sum | -2.70 | +4.68 | 0.999 |
| partition (max) | -2.82 | +3.05 | 1.000 |
Bending barely changes (A on the beam line pulls symmetrically; C pulls the arriving beam back toward its own centre). The delay
separates the two: summing adds A's and C's tails along the whole path (+1.85), partition only the stretches inside their own
regions (+0.22). Frequency returns in all. Late back-plane dose x3 with A present (the source deep in A's gradient): still not a
reflection measure.
Note: partition by depth fails at real scale: the Sun's depletion at 1 AU (~1e-8) exceeds Earth's own at its surface (~7e-10),
so Earth's region would not exist. A ridge by gradient (force balance, ~2.6e5 km from Earth) fits; inside it, the Sun's nearly
uniform gradient is shared by everything there (all falls together), leaving only tidal residues (solar tides): summed but
locally invisible -- which may be why no overlap is seen.

## Compressed core: does its own gradient hold two-component content? (core/core.py; logs core/c96_*.log, n 96, absorbing rim)
Cell size x shrink for r < 8 (tanh width w), coupling theta = |grad ln size| / 2 (mismatched, conf 0), seed pure L near k 0,
Gaussian sigma 4. Held = norm within r < 8 + 2w (radius differs with w: compare within a row, and the free row only for w 1).
| case | max theta | held t 20 / 40 / 60 / 80 / 100 |
| free (no core) | 0 | 0.001 / 0 / 0 / 0 / 0 |
| x0.5, w 1 | 0.13 | 0.060 / 0.002 / 0 / 0 / 0 |
| x0.5, w 4 | 0.04 | 0.32 / 0.001 / 0 / 0 / 0 (wider held radius) |
| x0.1, w 1 | 0.40 | 0.45 / 0.15 / 0.059 / 0.021 / 0.0075 |
| x0.1, w 4 | 0.12 | 0.35 / 0.004 / 0 / 0 / 0 |
Nothing is held. Only a deep (x10) and sharp (1 cell) core gives a leaky resonance: held falls x~2.7 per 20 ticks (lifetime ~20
ticks, about twice the crossing time); smooth gradients (w 4) let everything out like free space. Reason (from the reflection
table): one smooth shell reflects at most a few % per bounce (x2 step 0.022 at w = lambda / 8); an x10 change ~3x the log step
-> ~0.2. To trap needs near-total reflection: an enormous size contrast, or MANY layers (a periodic gradient = Bragg mirror, the
gap1d mass gap). So by the "smooth over many cells" rule a single gradient shell cannot be a particle's wall; holding needs
structured (layered / ridged) gradients. Resolution doubling not run (the negative follows from the converged reflection).

## Profiles (Philip: the gradient profile is unknown -- may follow the flux or be strongest at the centre) (core/p_*.log, on_*.log)
n 128, absorber beyond 48, held within r < 30 (on_*: within the onion), seed sigma 8, broad (k0 0) or sinc at k0 = pi/6.
- Broad seed, held t 40/80/120/160/200: none .17/.004/.003/1e-4/0; dip (x0.5, R0 12, w 3) .19/.004/.003/2e-4/1e-4; flux (cell size
  from the Taylor spheromak |B|, x0.5 at max, sphere 16) .17/.004/.003/1e-4/1e-4; onion (4 layers x0.5, period 6) .38/.12/.038/.013/.005.
  Dip and spheromak profiles = free space; only the layered onion holds back. The k0 = pi/6 seed (meant to match the layers)
  escaped faster (0.016 at 80): the walk's speed depends on direction, so the blocked wavelength is not the simple estimate.
- Onion layers (period 4), late e-fold of held content (ticks): x0.5: 2 layers 26, 4 layers 31, 8 layers 56; x0.25: 28, 57, 126.
  More layers and more contrast hold longer, ~x2 per doubling of either; not exponential in N yet (broad seed: content outside
  the gap leaks, the late tail is the best-held part) and no locking at these sizes. Period 4 is only 4 cells per layer: not
  resolution-checked (n 256 too heavy in 3D); a radial / 1D band check is the cheap way.

## 1D layered gradient: band gap, SR relations, locking (band/band.py, band.log)
zeta = ln(0.25) sin^2(pi x / P) repeated (layers of P cells), theta = |grad zeta| / 2 (coupling repeats every P/2 -> first gap near
2 pi / P). Frequencies in units of pi / P (physical, resolution-free).
- Gap converges on refinement: P 8/16/32/64 -> width 0.3120 / 0.2984 / 0.2955 / 0.2948, centre 2.027 / 2.044 / 2.049 / 2.050.
- Band above the gap (P 16) is exactly Dirac-like: (omega - centre)^2 = Delta^2 + c_eff^2 q^2 with Delta = half-gap (0.1491 vs
  0.1492), c_eff 0.979 (layered medium slightly slower than the bare walk). Max group velocity over the band 0.966 < c_eff.
  Time dilation: Delta / (omega - centre) [internal turn rate share] vs sqrt(1 - (v/c_eff)^2): 0.9995/1.0000, 0.9683/0.9689,
  0.8710/0.8718, 0.6806/0.6810, 0.4662/0.4630. L - R share = group velocity (0.242 at v 0.242, 0.717 at 0.717): speed is the
  translate share, the rest is turning. SR mass/speed relations come out of a gradient-made gap with no mass term.
- Locking: uniform core between N layers each side, absorbing leads; slowest in-gap mode, decay per tick x P (per layer crossing):
  | layers | 2 | 4 | 8 | 12 |
  | P 8 | 0.116 | 0.0147 | 2.7e-4 | 4.8e-6 |
  | P 16 | 0.125 | 0.0156 | 3.3e-4 | 7.1e-6 |
  | P 32 | 0.123 | 0.0157 | 3.4e-4 | 7.6e-6 |
  Exponential in the number of layers (x~45 per 4 more layers, ~x2.6 per layer), converged in P: escape is not just slowed but
  goes to zero as layers are added -- a lossless lock, in 1D. 3D needs the same in every direction (omnibalanced onion), and
  content inside the gap: the 3D onion runs used a broad seed and only 4 cells per layer.

## Self-consistent profile, 1D (scf/scf.py; scf_LR_a500.log): cell size set by the held content, eigenstate re-selected by overlap
Seed: L and R packets (wavelength 16, envelope 32) in a 512 ring; zeta <- mix of -alpha x source; state = eigenstate of the tick
with largest overlap with the previous one.
- Source = density |L|^2 + |R|^2: no layering at all (L and R are separate components, their density does not interfere); the
  state spreads to the whole ring and the gradient vanishes (alpha 20 / 100 / 500).
- Source = Re(L* R) (the L<->R turning term, the mass-like bilinear): layers form by themselves at exactly the content's Bragg
  spacing (cell size period 8 = wavelength / 2; alpha 100: x0.82 - 1 repeating); alpha 500: stronger, irregular layers
  (x0.33 - 1) after 150 iterations. But the layers fill the whole ring and the state stays extended (participation ~470 / 512,
  no trend): self-made layering, no self-localisation. alpha 2000: transient 6-cell localisation at iteration 0, lost.
-> The depletion source matters: density cannot make a lock, the turning term makes its own band structure. A localised lock
   needs the layers to end (a core with a finite onion): not found by this loop in 1D; open whether the envelope can close itself.
- Turning number (Philip: coils = a particular turning number, not trivial) (scf/turns.log): closed 256 ring, uniform seeds with
  4/8/12/16/24/32 turns, source Re(L* R). alpha 100: every turn number 4-24 sustains self-made layers of the same depth (x0.675),
  frequency = turns x 2 pi / 256 exactly; 32 turns (8-cell wavelength) loses them (lattice limit). alpha 500: unsettled (overlap
  0.67-0.86), partial bunching (participation 120-211) for 8-24 turns, no clean preference. -> A single closure only demands an
  integer; nothing in a uniform 1D ring selects a particular one. A particular turning number needs a second condition: a coil
  closes in two directions (around the tube and around the ring, p:q), and the layer spacing must fit both -- 2D torus surface next.

## Torus surface, self-consistent layers (torus/torus.py; logs torus/tor_Nv*.log, torw_Nv*.log) -- NOT CONVERGED
2D split-step L/R walk on a torus surface (aspect 2; geometry adds ln((R + a cos v)/R)), self term -amp x M x Re(L* R)
(resolution-scaled), seeds (p,q) = 10 combinations, 32x16 / 64x32 / 128x64, eigenstate re-selected by overlap (6 nearest).
- The loop does not settle: final overlap 0.3-1.0 at 32x16, 0.02-0.8 at 64x32, 0.000-0.27 at 128x64; the state jumps to other
  (often near-grid) modes; occupied share shrinks with resolution (0.13-0.46 -> 0.07-0.33 -> 0.02-0.17); layers reach x0.000 at
  128x64 without a response width. With a fixed physical response width (3 % of the poloidal circumference) the layer depth stays
  bounded (x0.25-0.84) but the state still wanders. Frequency stays at the seed's (the shift-invert target follows it), so no
  (p,q) selection can be read. Inner/outer preference flips with resolution (0.77 -> 1.3): unresolved.
- Diagnosis: method, not physics: in 2D the spectrum near any frequency is dense, and overlap-following hops between near-degenerate
  states; without a response width the self term collapses to the grid (diverges on refinement). Next: time-domain version
  (evolve the content, let the cell size follow a running average of its turning with a fixed physical width) and read which
  (p,q) persist, at 2-3 resolutions.
- Tick-by-tick torus (torus/tick.py; logs torus/tk_a*_Nv*.log): content evolves, cell size follows a running average of
  Re(L* R) (over 2 poloidal crossings, response width 3 %), 100 crossings, 3 noise seeds (10 %); measure = share of L still in
  the seed (p,q) mode, at 32x16 / 64x32 / 128x64:
  - geometry only (amp 0): not converging even here: (3,2) 0.63 / 0.026 / 0.002, (2,1) 0.02 / 0.40 / 0.58, (4,3) 0.87 / 0.08 / 0.008;
    the share depends on which modes the lattice makes nearly degenerate at each resolution (mixing over 100 crossings).
  - amp 0.5: 0.02-0.69, seed scatter up to +-0.1, ranking changes with resolution: no preferred (p,q).
  - amp 2: everything scrambles (< 0.04) at all resolutions; layers x0.6-1.
  -> No (p,q) persists in a converged way; "keeps its mode" is not a converging observable on a lossless torus (all mixing).
  Philip (during the run): cell size may act as a different tick rate or as a different throughput per tick -- same result
  (local speed = size x rate); throughput is the implementable form. The two-component walk can only slow content by turning
  it (mass), so refraction needs a resting share per cell (TLM-style stub), which would put bending, delay and coupling in
  one walk.

## Refraction trap around one body (gallery/gallery.py; logs gallery/g_*.log) -- Philip: lensing / rebound locally around a body
2D TM field, matched eps = mu = n(r) = 1 + K (smooth core edge r 40, width 4) + 2m / sqrt(r^2 + rc^2) (1/r tail, m 2): pure
refraction, no reflection. Trap condition: n*r peaks at the core edge then dips (K 1: 70.4 at r 36 -> 51.2 at r 46; K 0: monotonic).
Seed: angular mode ell at the edge. Held = energy within r < 52.
| | t 500 | 1000 | 3000 | 6000 |
| K 0 (1/r only), ell 16 | 0 | 0 | 0 | 0 |
| K 0.5, ell 16 | 0.038 | 0.003 | 0 | 0 |
| K 1, ell 8 | 0.25 | 0.090 | 0.002 | 2e-5 |
| K 1, ell 12 | 0.55 | 0.48 | 0.31 | 0.14 |
| K 1, ell 16 | 0.74 | 0.67 | 0.57 | 0.51 (h 0.5: 0.55) |
| K 1, ell 20 | 0.92 | 0.88 | 0.75 | 0.69 (h 0.5: 0.69) |
| K 1, ell 24 | ~1 | 0.87 | 0.84 | 0.79 |
| K 2, ell 16 | ~1 | 0.98 | 0.96 | 0.99 |
- Ordinary 1/r lensing traps nothing; a core whose edge makes n*r dip traps, and the hold rises steeply with ell (late leak per unit
  time 1.7e-3 / 2.6e-4 / 4.0e-5 for ell 8 / 12 / 16: x~6.5 per 4 turns) and with core strength (K 2: no measurable leak over 6000).
  ell >= 16 flattens near 3e-5 (mixture of radial orders still draining; a mode-filtered measure and longer runs needed).
- The trapped frequency is set by the turning number: 0.136 / 0.195 / 0.251 / 0.308 / 0.362 for ell 8-24 = ell / (n r)_max
  (0.0142 ell) -- converged on refinement (ell 12: 0.1947 / 0.1948; 16: 0.2513 / 0.2534; 20: 0.3078 / 0.3099). Rest frequency =
  mass in this picture (confined massless content, m = h-bar omega / c^2, bag / Kaluza-Klein-like), fixed by (profile, ell).

## 3D refraction trap (gallery/gallery3d.py; logs gallery/g3_*.log): Yee 128^3, matched eps = mu = n(r), core 30 (edge 3.75),
1/r tail (m 1.5); divergence-free ring seed of ell turns (div E 6e-8). Held = energy within r < 41.
| | t 500 | 1000 | 2000 | 3000 | 4000 | late leak / unit time |
| K 0 (1/r only), ell 14 | 4e-5 | 0 | 0 | 0 | 0 | gone |
| K 1, ell 14 | 0.40 | 0.35 | 0.30 | 0.25 | 0.21 | 1.8e-4 |
| K 2, ell 8 | 0.54 | 0.46 | 0.39 | 0.34 | 0.32 | 1.0e-4 |
| K 2, ell 14 | 0.91 | 0.91 | 0.83 | 0.81 | 0.79 | 2.9e-5 |
| K 2, ell 14, ring tilted 37 deg | 0.92 | 0.88 | 0.83 | 0.81 | 0.79 | 2.8e-5 |
| K 2, ell 20 | ~1 | 0.95 | 0.96 | 0.97 | 0.96 | 2.1e-6 |
The 3D trap holds as the 2D one: none without the n*r dip, hold rising steeply with turning number (leak x~50 lower from ell 14 to
20) and core strength; a ring tilted off the lattice axes holds the same (0.785 vs 0.789 at 4000): no lattice-preferred plane
(omnibalance at the level of the lattice). Resolution doubling (256^3, ell 14 and 20) running, ~2 h.

## 3D trap resolution doubling (256^3, h 0.5) vs 128^3, K2, held at t 4000 / late leak
- l14: 0.789 / 2.9e-5 (h1) -> 0.848 / 9.7e-6 (h0.5)
- l20: 0.958 / 2.1e-6 (h1) -> 0.990 / 1.2e-6 (h0.5)
- refinement raises held and cuts leak (x3 at l14): part of the coarse leak is grid scattering; the trap survives refinement and the coarse grid under-reads it
- late leak still noisy (beating, held > 1 excursions); mode-filtered leak needed before quoting a physical leak ratio

## Discussion: Faraday/Ampere and reconnection
- Bond/loop lattice (12-14/15) is already Ampere (bond update from loop circulation) and Faraday (loop update from bond
  circulation); bond capacity = eps0 part, loop inertia = mu0 part.
- Linear void: overlapping bundles superpose; field-line connectivity changes freely, no current sheet, nothing released.
  Real void nonlinearity (Euler-Heisenberg, ATLAS light-by-light) only near the Schwinger field.
- A reconnection event needs carriers holding the flux, with freezing breaking at the cell scale (Harris-sheet "without
  resistivity" idea; rate must be resolution independent). Carrier candidates: cold charged fluid (imports the force law) or
  walk content on bonds (ours). Control: content-set cell size (void response, as the SCF runs).
- Perf: numpy 128^3 ~2.5 min/run, 256^3 ~2 h; numba/C++ when sweeps need it.
- correction: gallery3d.py saves no fields; the single-mode leak needs reruns with a mode projection (TODO 1 in agent.md)

## Evening: 3D trap single-mode leak (gallery3d.py updated)
- Fixed: held/total read E and H half a tick apart (Yee leapfrog) -> held beat and exceeded 1. Now energy = 1/2 n (E^2 +
  H(-1/2).H(+1/2)): smooth, monotonic (64^3 smoke: total 0.99995 at t 100). Earlier "beating" was this artefact.
- Fixed: tilted seed used different planes for the ring (psi) and the field direction; now E = discrete curl of A = psi z'
  (div E 1e-16 at any tilt). The 12-16 afternoon tilt run tested a mixed seed.
- Added: azimuthal m spectrum on the ring shell (cylindrical components in the ring frame), 32 ring probes of the normal H,
  line envelope at the probe peak (sliding window --win) -> per-mode leak; --out npz.
- Running (18:18): 128^3 K2 l8 / l14 / l14 tilt 37 / l20 to T 8000; 256^3 l14 to T 4000.
- 128^3 K2 to T 8000 (held / late held leak): l8 0.261 / 4.8e-5, l14 0.735 / 1.6e-5, l14 tilt 37 (correct seed) 0.732 /
  1.6e-5, l20 0.942 / 5.1e-6 -> leak x~3 per +6 in ell; no lattice plane preference.
- Seeded ring pattern does NOT persist: probe line at the ring falls to 5-10 % while held stays 0.74 (l14); azimuthal top m
  drifts 14 -> 12, 11; neighbouring lines hold or grow. m_l14_polar.log: trapped energy by |cos polar| bins (0-.2 ... .8-1)
  t 500 0.63/0.29/0.07/0.01/0.00 -> t 4000 0.28/0.33/0.29/0.09/0.01 (uniform sphere 0.2 each): content keeps ell and edge,
  orientation spreads over the sphere (degenerate multiplet = omnibalanced spread). Leak must be read from held energy.
  Open: lattice-driven vs seed not an eigenmode -> polar bins at 256^3 (spreading should slow if lattice-driven).
- Philip: two components expected, so the dipole (axis) must come from somewhere. Standing seed cos(ell phi) = two
  counter-rotating parts, net circulation 0. Added --rot (rotating seed: H from the quarter-shifted sin pattern, omega 0.216).
  128^3 l14 rotating (untilted / tilt 37): sense held, ring m=14 power +/- 92 / 138 (halves 93 -> 78, 118 -> 230); held
  0.70 / 0.69 at t 4000 (standing 0.785; seed not an exact mode). Polar spread SAME as standing (0.284 vs 0.281 equator bin)
  -> spreading is not orientation wander (withdrawn).
- Radius split (m_l14_rot_r.log): content inside r < edge + w 0.81 -> 0.72 (t 500 -> 2500), outside <= 0.07; the polar
  spread is inside the core (equator bin 0.52 -> 0.37 -> 0.30 -> 0.26, slowing), top m stays 14: the seed reshapes into
  the trap's own modes (same m and sense, more polar / radial structure). Trap holds energy, turning number and circulation
  sense; net circulation = axis (dipole candidate), standing = balanced, no axis. Next: let it settle, read the settled shape.
- 256^3 l14 standing (m_l14_h0.5.log) vs 128^3 at t ~4000: held 0.847 vs 0.785; seeded mode share of start 0.26 vs 0.03, of
  shell sum 0.86 vs 0.27-0.33; line decay 1.7-2.1e-4 vs 2.5-4.3e-4; held late leak 1.3e-5 vs ~1.6e-5; probe omega 0.2168 vs
  0.2160. -> pattern reshaping is mostly grid-driven (shrinks on refinement); trapped frequency resolved.

## Handover summary (moved from agent.md, 2026-12-21)
## A-13. 2026-12-16 (exp/2026/12/16/status.md; code gradwalk/, core/, band/, scf/, torus/, gallery/, abc/ (+ 12/15/lens/lens.py))
- Cell-size gradient as L<->R coupling in the 3D walk (theta = |grad ln size|/2): vacuum free; reflection converges 2nd order to
  continuum coupled-mode (1 % at ~70 cells/wavelength). Size and tick changing together (lensing factor 2) = no coupling.
- Lens: delay doubles like bending (both/one 2.20); frequency returns at C. Three bodies: delay separates summed vs partitioned.
- Confinement: one smooth gradient shell holds nothing; 1D layered gradient = band gap = exact Dirac band (Delta = half gap,
  time dilation sqrt(1 - v^2/c_eff^2), speed = L-R share): SR limits with no mass term; cavity leak x2.6 per layer.
  SCF: turning-set size makes its own Bragg layers but no self-localisation; torus (p,q) unconverged.
- Refraction trap (gallery/, matched eps = mu = n): needs n*r to peak at the core edge then dip; frequency = ell/(n r)_edge
  (mass). 2D: hold rises steeply with ell and core strength. 3D 128^3 (held at t 4000 / leak): K1 l14 0.21; K2 l8 0.32,
  l14 0.79, l14 tilted 37 deg 0.785 (no lattice preference), l20 0.96. 256^3: l14 0.848 / 9.7e-6 (x3 less leak), l20 0.990 /
  1.2e-6 -> trap survives refinement, coarse grid under-reads it. Late leak still beating -> mode-filtered measure needed.
- Discussion: reconnection in a linear void is free connectivity change (no sheet, nothing released); a real event needs
  carriers holding flux, with freezing breaking at the cell scale. Bond/loop lattice (12-14/15) already = Ampere/Faraday
  (bond capacity = eps0 part, loop inertia = mu0 part); missing piece is a carrier. Python/numpy fine at 128^3 (~2.5 min),
  256^3 ~2 h -> numba/C++ only once sweeps need it.
