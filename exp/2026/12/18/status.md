# 2026-12-18

## Discussion (Philip)
- "cheaper" wrong term: structure is not a lower-energy state; candidates: blocked (no out path) vs balanced (omnibalanced).
- A knot can have no out path (Klein bottle); the discrete/nuclear-scale substrate may differ from the emergent 3D;
  omnibalance is fractal-like, planet-like behaviour at all scales. We are looking for strong/weak analogues from geometry
  and behaviour. Reading: strong = no out path, weak = handed change between locked forms.
- Rewiring not needed: discrete layer = switching automaton, structure = self-cycling patterns, so "no out path" would be
  a cycle closed under the rule (no transition sheds content), not lattice topology.

## Self-cycling pattern search, 12-13 swap rule (--pool) (cycles/cycles.py, cycles/cyc_inspect.py)
Single cluster of k minority sites in an all-0 vacuum, periodic n 16, stores uniform bg + e extra on the cluster; full state
compared every 64 ticks (schedule period) up to translation; 64000 ticks; k 2-24 x bg 0/1/2 x e 0/8 x 4 seeds (search_n16.log).
Energy and count exact in all runs.
- k 2 (two singles): exact mover, 8 cells per 192 ticks, no stores used (also at n 24): a free cyclic carrier (photon-like).
  The "bounded" k 2 cases with extra energy are this mover wrapping the n 16 box.
- k 24 bg 0: 2 of 8 settle into exact bounded cycles (period 128, 1216) after ~40000 ticks, compacting (rms 1.7 -> 1.2), all 24
  in one piece; released wall energy (60-85 store units) sits as a halo out to 5.5-8 (= half box).
- Everything else: no repeat in 64000; bg >= 1 melts clusters (activity rises with bg and k).
- Kicks on the k 24 cycle (+1 store at a cluster site, 6 times): sheds one single, retakes it, returns to an exact cycle
  (period 192 / 128 / 384); +4 kicks: no cycle within 64000 but still whole (single shed and retaken).
- n 24, same seed: no cycle in 64000, 22 in the main piece + 2 singles, halo to 7.4.
-> Exact bounded cycles need the halo to wrap the box (closed box); the cluster itself is a cold-vacuum droplet (12-13
condensate): held because the cold context cannot pay for evaporation, melts with any ambient. Not a blocked out path.
The pair mover is exact and costless. Open: a rule where the cycle itself, not the cold context, forbids shedding.

## No-free-single rule (cycles/nofree.py; sparse BCC, deterministic, energy and count exact in all 180 runs)
Single hops (one hex direction per tick) + optional pair translations; optional constraint: no move may leave an isolated site;
wall change paid from pooled stores of involved sites. n 12, k 8/16/24, bg 0-3, 3 seeds, 48000 ticks (nf_*.log).
Largest piece / number of pieces at the end:
- plain (no constraint, no pairs) and pairs-only: bg 0 holds (k 24 whole); bg >= 1 all singles.
- constraint, no pair moves (no departure unit at all): bg >= 1 still fissions into 3-9 pieces of 2-9 (split by single hops
  that leave every piece >= 2).
- constraint + pair moves: bg >= 1 melts into 2-3 site pieces (k 24: 10-11 pieces); bg 0 whole, exact cycles.
- + 8 ambient pairs: bg 0 the cluster absorbs pairs (k 8 -> 11); bg >= 1 melts as above.
-> Forbidding single shedding only moves the evaporation unit to 2-3 site pieces; the threshold is unchanged (bg 1 already
melts). Any rule whose departure cost is a fixed local surface cost melts once the ambient pays that local cost; cold context
remains the only holder. Confinement needs a departure cost that grows with separation (something conserved that must
stretch between the piece and the cluster, breaking only by making a new pair) = strong analogue candidate.

## Stock-take (Philip: scale is way off, coarse error untestable at the discrete scale; do we have the field layer?)
From the lattice FIELD (Maxwell written on the Kelvin lattice, leapfrog: Faraday and Ampere + displacement are inputs):
photon (2 polarisations, isotropic 1e-3, Gaussian beam), Larmor T^-4 / inverse square / sin^2 theta, Casimir (ideal,
Boyer, Lifshitz direction, no regularisation), refraction from idealised charges, c^2 = 3/2 from incidence counts.
These validate the lattice geometry, not a substrate rule: any consistent discretisation of Maxwell gives them.
From discrete AUTOMATA: Ohm/Kirchhoff + Thomson minimum (rotor-router 12-06), Saha / bound droplets (swap 12-12/13), a
costless pair mover (12-18). Missing: wave with 2 polarisations (plaquette flips: no wave; integer photon = rounded field
rule, freezes at small amplitude), induction/inertia (rotor purely resistive, no mu0), Ampere, displacement, radiation, Casimir.
e0/u0: c^2 = (loop area count / loop inertia) / (bond length count x bond capacity) is a counting identity; capacity and
inertia are still inputs, never produced by a rule; treated as independent dials (Philip: c is a product, one operation?);
4 gapped flat modes (sqrt 24) + 2 static per cell unread; live3d energy offset unexplained. Not settled.
-> Relations before geometry: the automaton must produce the field layer (wave, then storage/inertia = induction) before
particle work. Particle line (bands, carriers, traps, nofree) paused. Philip: return to a cylinder setup, large
(R 100, H 500), leaving room to double.

## Exactly repeating wave? (Philip: "we should be able to create an actual wave that repeats forever, even if idealised";
"the error is where the secrets are") -- Bloch check on the 12-07 Kelvin field (07/receiver/bloch.py)
- No magic (dispersion-free) time step exists, not even along [100]: the photon branch is bent by coupling to the gapped
  loop branches; along [100] it meets one of them at the zone edge (both 3.464 = sqrt 12).
- Exact sum rule, every k: sum of all 8 branch omega^2 = 96 (= trace C^H C, 24 plaquettes x 4 bonds). Along [100] pairwise:
  omega_photon^2 + omega_partner^2 = 24 exactly. At k -> 0 the 4 gapped branches hold all 96; whatever omega^2 the photon gains
  is lost by the loop branches. -> the photon's dispersion "error" is bookkeeping with the loop (u0-side) modes: the
  candidate secret, and the link to e0/u0 loops / virtual-photon bookkeeping.
- Consequence: a wave that returns bit-exactly needs a branch with no loop partner (idealised, e.g. 1D Courant-1), and the
  de-idealised error is then measured as transfer into the loop branches.
Philip: the substrate may not be perfectly representable with a Kelvin lattice (it is a representation), so the error
points to that mismatch. -> compare representations: error parts that change with the representation (Yee cubic: pure
dispersion, no loop branches; Kelvin: loop branches + sum rule; others) are representation artifacts; what is common, or
how the error shrinks as the representation changes, says what the substrate's connectivity must be.

## Representation comparison (reps/reps.py; Bloch, equal site density, unit capacity/inertia, bond field per neighbour bond,
loop field per minimal cycle; 100 directions)
| rep | bonds/loops per site | extra branches | speed error kh .25 / 1.0 (mean, worst) | polarisation split kh .25 / 1.0 (max) | loop-sum |
|---|---|---|---|---|---|
| sc (Yee) | 3 / 3 squares | 0 | -0.16 % (-0.26) / -2.5 % (-4.1) | 0 / 0 | varies 14 +- 5 |
| bcc (Kelvin) | 4 / 12 four-cycles (incl. skew) | 1 at 4.90 | -1.0 % (-1.2) / -15 % (-18) | 0.44 % / 7.9 % | varies (pairs sum to 96) |
| fcc (rhombic dodec.) | 6 / 8 triangles | 3 at 2.83 | -0.19 % (-0.24) / -3.0 % (-4.1) | 0 / 0 | 24 exactly, all k |
curl.grad = 0 to 1e-15 in all (exact discrete identity). All errors ~ (kh)^2.
-> Kelvin is the worst of the three at equal density: 6x the speed error and the only one with birefringence (polarisation
split ~ (kh)^2, from the skew loops). FCC triangles: Yee-level dispersion, no birefringence, AND an exact constant loop-sum.
Representation artifacts so far: birefringence (Kelvin), extra-branch count, anisotropy pattern. Common to all: speed
deficit ~ (kh)^2 (lattice dispersion = the "lossy" continuum derivative vs exact difference).
Philip: Maxwell is itself an idealisation (photons superimpose infinitely, known false). -> every linear field lattice
inherits it; a physical error test is superposition failure: crossing waves, deviation vs amplitude (light-by-light:
Euler-Heisenberg ~ (E/E_s)^2, seen at ATLAS 2017). Rounding in integer rules also breaks superposition but with an
amplitude-independent absolute size -> the two are separable by their amplitude scaling.
Philip: continuous methods are idealisations themselves. -> "error vs omega = c k" measures one idealisation against another,
not against the substrate. Reference-free measures: exact discrete identities (curl grad = 0, Gauss), counts (branches, loop
sums), representation vs representation, and self-convergence (difference between successive doublings, no continuum
target). Fixed anchors are observations only (vacuum dispersion and birefringence bounds from distant GRBs / polarised
sources), which any representation must pass at real k h (~1e-23 and below).

## Error function vs resolution (reps/errfun.py; exact Bloch, 30 kh values 0.02-1.2, 5 directions; Philip: various resolutions,
approximate the function of the error). cyl/wave.py cylinder runs stopped (linear rule: Bloch already exact); R250 H1000
h 4 results kept in cyl/ladder/ (overlap after one transit sc -0.72 (h 2: +0.78), bcc 0.90, fcc 0.86, energy exact).
eps(kh) = omega/(c0 k) - 1 = a1 (kh)^2 + a2 (kh)^4 + a3 (kh)^6; fits to 4e-10 (Yee), 3e-8 (fcc), 2e-8-7e-5 (bcc, worst where
the photon nears its loop partner). Yee reproduces the closed form (a1 -1/24, a2 +1/1920 on [100]).
Leading term in every representation has the cubic form a1(n) = alpha + beta (nx^4 + ny^4 + nz^4):
| rep | alpha (isotropic) | beta (cubic) | a1 [100] / [110] / [111] | birefringence b1 |
|---|---|---|---|---|
| sc (Yee) | 0 | -1/24 | -0.0417 / -0.0208 / -0.0139 | 0 |
| fcc | -0.0496 | +0.0331 | -0.0165 / -0.0331 / -0.0386 | 0 |
| bcc (Kelvin) | -0.2454 | +0.1404 | -0.1050 / -0.1754 / -0.1983 | 0.072 [110], 0.046 [210], 0.043 [321]; 0 on [100], [111] |
-> each representation's error is 2 numbers at leading order (+ Kelvin's birefringence); the higher orders are the "dropped
terms" and are small and regular. Leapfrog time stepping adds an isotropic +(c dt)^2 k^2/24 that can cancel alpha (fcc,
bcc) but never beta; Yee's error is purely cubic. beta has opposite sign in Yee vs fcc/bcc -> a mix can null it.
These are representation fingerprints; a substrate-level error would have to show up as something outside this form
(amplitude dependence, a fixed per-transit share, a non-(kh)^2 law).

## Spherical form (Philip: are we missing a spherical coordinate form?) -- reps/sph.py, Y_lm fit over 600 directions, l <= 10
(odd l and l 2 at 1e-6-1e-5 = quadrature noise)
| rep | a1 (kh^2): l0 / l4 (l4/l0) | a2 (kh^4): l0 / l4 / l6 / l8 | split b1: l0 / l4 / l6 / l8 |
|---|---|---|---|
| sc (Yee) | 0.0250 / 0.0073 (0.29) | 2.3e-4 / 1.3e-4 / 9e-6 / 1.8e-5 | 0 |
| fcc | 0.0297 / 0.0058 (0.19) | 1.8e-3 / 4.8e-4 / 4.8e-4 / 1e-5 | 0 |
| bcc (Kelvin) | 0.161 / 0.024 (0.15) | 1.3e-2 / 4.8e-3 / 1.6e-3 / 2.6e-4 | 0.034 / 0.0087 / 0.016 / 0.0021 |
-> leading order = l0 (isotropic) + l4 (cubic) only; higher orders open l6, l8. Kelvin is the most isotropic relative to its
size (l4/l0 0.15) but the largest in absolute terms; its birefringence is mostly l6. The lowest anisotropic l is set by the
representation's symmetry group: cubic -> l4; icosahedral-type (quasicrystal) -> l6 first; statistically isotropic (random)
-> l0 only on average. Also untested: spherical waves from a point source (the wavefront would carry the l4 term directly).
Philip: a quasicrystal implies an equilibrium of a sort; a random representation would probably decay to equilibrium.
-> the representation is itself a relaxed state, not a free choice. Known equilibria: centroidal Voronoi (Lloyd, equal-cell
"pressure") -> BCC/Kelvin is the best lattice quantizer in 3D (random starts end polycrystalline BCC with defects);
minimal-surface equal-volume foam -> Weaire-Phelan (A15, 2 cell kinds) beats Kelvin by 0.3 %; FCC = densest packing.
Test: relax random points under each rule, see what emerges, then measure its error spectrum (l0/l4/l6, birefringence);
grain boundaries/defects left by the relaxation = the residual error of a decayed representation.

## Pressure-mediation relaxation (relax/lloyd.py; Philip: "pressure mediation, paths of least resistance, this is what it is")
Lloyd (generator -> own Voronoi centroid) from random points, periodic cube, n 1024 (BCC fits) and 864 (FCC fits), 3 seeds,
1000 iterations (lloyd_1000.log, final states relax/states/). Validated on perfect lattices (G and face counts exact).
G 0.1145 -> 0.07963 (it 100) -> 0.07925-0.07928 (it 1000; BCC 0.078543, FCC 0.078745); still creeping (centroid move ~2e-4).
14-faced 38-43 %, 13-faced ~28 %, 15-faced ~21 %, 12-faced 6-8 %; volume spread 4 %. Same in both boxes, all seeds.
-> pressure mediation alone does not reach a lattice: it stalls in a disordered (glassy) state 0.9 % above BCC, with Kelvin-like
mean face count but mixed cells (the known 3D Lloyd trap). Reaching BCC would need kicks/context (annealing).
Next: photon spectrum on these relaxed states (Delaunay bonds, triangle loops, Hodge weights = dual area / length = the
least-resistance network): dispersion vs a lattice, and a new error kind a disordered representation should have:
scattering (loss), not just phase.
Philip: Landau damping is another form of pressure mediation, likely pointing at something important. Reading: collisionless
damping = phase mixing of a coherent wave into a continuum of nearby frequencies (resonant exchange, no loss; recoverable as
an echo). In a lossless disordered representation the plane wave's coherent share decays the same way: spread over many
eigenmodes in a narrow window (width) -> the disorder "error" would be Landau-like (reversible dephasing), not dissipation.
Test after the spectra: decay of the plane-wave overlap vs time (= transform of the in-window distribution), then an echo
(reverse/second pulse) to show it is recoverable.

## Photon spectrum on relaxed vs perfect representations (relax/spectrum.py: periodic Delaunay bonds (~7/site), triangle loops,
DEC weights star1 = dual area / length, star2 = dual length / area; dense eigensolve; plane-wave test field per k (|m| <= 3)
and 2 polarisations; coherent share = weight within +-10 % of the median frequency; logs relax/spec_*.log)
- Perfect BCC (n 1024) / FCC (864): width 0, coherent 0.99-1.00; speed error anisotropic (kh 1.87: BCC [003] -0.032 vs [122]
  -0.042; FCC [003] -0.023 vs [122] -0.057); BCC polarisation split up to 2.5 % ([023]); FCC none. (FCC Delaunay degenerate:
  139 non-positive bond weights.)
- Relaxed (Lloyd glass, n 1024 and 864, seed 0): speed error depends on |k| only ([003] -0.041 = [122] -0.042): l4 gone,
  isotropic; polarisation split <= 0.2 %; NEW: Landau-like spreading over nearby eigenmodes, width/omega 2e-4 (kh 0.62) ->
  1.0e-2 (kh 2.25), ~ (kh)^3.1 (damping rate ~ k^4, Rayleigh-like); coherent share 1.000 -> 0.970 (1 - coh ~ (kh)^4.6); static
  leak <= 7e-4. Both box sizes agree.
-> a decayed (relaxed, disordered) representation trades the lattice's anisotropy and birefringence for isotropic dephasing:
a new error kind outside the (kh)^2 phase form. At real kh (~1e-23) the dephasing (~k^3-4) is negligible, so it passes the
GRB bounds. Next: time decay of the plane-wave overlap and an echo (reversible = Landau-like, vs real loss).
Philip: "collision" is an imported term invented to separate macro observations; it is a wrapper on "interaction".
-> drop "collisionless": Landau damping and collisional damping are both interaction (with a continuum vs with discrete
partners). The dephasing above = interaction of the wave with the representation's own structure.
Philip: it's pressure mediation, between two "contexts". -> the dephasing is exchange between the wave's context and the
representation's (cells') context; mediation is two-way, but here the cells are frozen (one-way: the wave adjusts, the cells
cannot). Tests: (1) echo = the exchange returns; (2) live representation: the cells respond to the wave (weighted Lloyd,
cell size set by local field energy = pressure), so the two contexts can balance; watch for a cell-size gradient that
follows the wave (index change -> focusing), the "B's gradient" link.
Philip: the wave is ON the cells, so it is two cell patterns. -> no wave-in-a-medium: the arrangement (sizes/positions) and the
wave (bond states) are two patterns of the same cells; the dephasing is exchange between a coherent pattern and the irregular
relaxed pattern. Our split (fixed geometry + field on it) is a modelling artefact; a live version must update both patterns of
one cell state under one rule, with one energy count covering both.

## Two cell patterns, live (relax/live2d.py; 2D, periodic Delaunay, fixed topology): arrangement = positions with mass M,
area pressure kA 1 + edge tension kL 1 about the rest state; bond pattern = D on edges, flux on triangles, kept as counts when the
geometry moves; DEC cotangent weights; one energy = motion + arrangement + bond pattern. Forces = finite differences to all digits;
palindromic splitting, energy error 2nd order (5e-5 at dt .025). Packet lam 8, width 12, n 4096, 3 transits (logs relax/live/).
- Exchange share ~ amp^2 (tri, M 1: field 0.9987 / 0.976 / 0.758 at amp .03 / .1 / .3), partly returns (amp .1: 0.976 -> 0.971 ->
  0.989); area change follows field energy (corr +0.72..+0.83); superposition fails via the cells (overlap at 3 transits 0.25 vs
  frozen 0.66), no nonlinearity in the bond rule.
- Inertia scan (tri, amp .1, field lost at 2 transits): M .3 0.26 %, 1 2.9 %, 3 0.94 %, 10 0.034 %, 100 0.0035 % -> resonance near
  M 1 (cells' own frequency vs the wave's pressure at 2 omega). Area-field correlation flips sign across it: M <= 1 cells grow where
  the wave is, M >= 3 cells shrink (compress) where the wave is (driven-oscillator phase flip).
- M 3: overlap after 3 transits 0.85 vs frozen 0.66 (M 10: 0.70): compressing cells counteract the lattice dispersion -> candidate
  balance of dispersion and the cells' response (soliton-like). Running: M 3 amplitude scan over 6 transits.
- Relaxed (2D Lloyd) arrangement: frozen dephasing much stronger (overlap 0.24 at 3 transits vs tri 0.66); live M 1 similar
  exchange; amp .3 inverts thin triangles (NaN; fixed topology limit). (2D Lloyd first version read the corner image; fixed.)
M scan / amplitude, 6 transits (live/*_6.log), overlap with start at transits 3 / 6 (frozen tri 0.66 / -0.04; frozen relaxed 0.24 / -0.58):
tri M 3: amp .03 0.68 / -0.00; .1 0.85 / 0.42; .2 0.71 / -0.14; .3 -0.27 / -0.17. tri M 5 amp .2: 0.88 / 0.64 (best).
relaxed M 3 amp .1: 0.66 / 0.41 (vs frozen -0.58); amp .2 inverts triangles (NaN, fixed topology).
-> a balancing amplitude exists for each cell inertia (coherence peaks at an intermediate amplitude, optimum moves up with M);
the compressing cells hold the packet against both lattice dispersion and disorder dephasing. Not yet a perfect hold (width
fixed at 12, overlap metric also counts the amplitude-dependent phase/arrival shift). Philip: does this point at discrete
values linked to Planck's constant? -> test: per wavelength, find the best-holding packet (amplitude x width) with a
shape-only metric, then packet energy vs frequency (Planck-like if E* ~ nu).

## Planck-like test (relax/planck/, 40 runs: tri n 4096, M 5, lam 6/8/12/16 x width 8/12 x amp .05-.3 + frozen, 4 transits)
Shape metric (energy envelope, best shift) barely separates live from frozen (0.85-0.99 everywhere) -> width ratio used instead.
Width ratio at transit 4 (frozen / amp .05 / .1 / .2 / .3):
lam 6 w 8: 1.078 / 1.063 / 1.030 / 0.918 / 0.860;  w 12: 1.017 / 1.009 / 0.995 / 0.949 / 0.909
lam 8 w 8: 1.058 / 1.050 / 1.030 / 0.985 / 1.035;  w 12: 1.017 / 1.013 / 1.006 / 0.988 / 1.011
lam 12 w 8: 1.023 / 1.018 / 1.012 / 1.037 / 1.165; w 12: 1.004 / 1.002 / 1.002 / 1.016 / 1.084
lam 16 w 8: 1.014 / 1.010 / 1.009 / 1.056 / 1.206; w 12: 1.003 / 1.001 / 1.002 / 1.022 / 1.089
-> a no-broadening (balance) amplitude exists only at short wavelength (lam 6, 8: cells compress, packet narrows above it);
at lam 12, 16 the cells' response broadens the packet at every amplitude (no balance). Interpolated balance energies:
lam 6: E* ~4.2 (w 8), ~2.7 (w 12); lam 8: ~7.2 (w 8), ~8.7 (w 12) -> E* grows with wavelength, not E ~ nu; no clean law
(two points, width-dependent). Not Planck-like in this setup. Caveats: fixed widths, 2D line packets (energy per box height),
cell stiffness/inertia fixed (kA kL 1, M 5); the balance band sits where lattice dispersion is large (kh ~ 1), i.e. it is
balancing a representation error, not a substrate-scale property.

## Cell stiffness / inertia scan (relax/stiff/, 54 runs: lam 12, 16, w 12, kA = kL = k 0.25/1/4, M set so Omega_c/2omega 0.2/0.3/0.45,
amp .1-.3, 4 transits; frozen width ratio lam 12 1.004, lam 16 1.003)
- Exact similarity: runs with equal amp^2/k (field energy / stiffness) and equal Omega_c/2omega are identical (e.g. lam 12 r .2:
  k .25 amp .1 and k 1 amp .2 both width 1.0003, field 0.999425 / 0.999424). Only two numbers matter: E/k and the frequency ratio.
  -> any balance energy is E* = k x f(ratio, kh): the cells' stiffness sets the energy scale.
- lam 12, r .2: width vs x = amp^2/k: .0025 1.0030, .01 1.0023, .0225 1.0014, .04 1.0003, .09 0.9991, .16 1.0015, .36 1.025 ->
  balance (width 1) at x ~ .05 and ~ .12, over-compression between. Larger r (cells faster) or x: broadening grows (to 1.63).
- lam 16: best width 1.0004 (r .3, x ~ .03-.04) vs frozen 1.003: ~90 % of the dispersion compensated, never crosses 1.
- Balance x* grows with wavelength (lam 8 ~ .02 at r ~ .29, lam 12 ~ .05 at r .2) -> E* rises with wavelength, not E ~ nu.
Reading: long-wavelength balance is reachable but tiny (it compensates a 0.3 % lattice broadening); the energy scale is the cells'
stiffness; no Planck-like E ~ nu in this 2D elastic cell model.
Philip: Planck is a product itself, not a law per se. -> look for what h is a product of, not for E ~ nu. In the cell model the only
action-like product of the cells' own quantities is sqrt(k M) h^2 (stiffness x inertia x spacing^2). Balance action E*/omega
in those units (w 12): lam 6 ~1.1, lam 8 ~5.0, lam 12 ~7.7 -> not a fixed multiple; the balanced packet carries no fixed count
of cell actions here. Continuous cells cannot carry a count; the 12-05 reading (tick = switch, E = K nu, K switches per period,
memory project_time_is_face_switching / project_h_offload_quantum) needs discrete steps in the arrangement.
Philip: triangles make him think of shock diamonds -- another lattice layout possibly. Reading: Mach diamonds are a standing
compression/expansion lattice that a moving pattern builds when its pressure does not match the ambient (two contexts again);
spacing set by the mismatch (~ D sqrt(M^2 - 1)). Candidate: the layout is not imposed but is the standing pattern of pressure
mediation between a moving pattern and its context. Check: do the stepped levels in discrete2d organise into a periodic
(diamond) pattern around/behind the packet, with spacing set by a speed ratio?

## Discrete size steps (relax/discrete2d.py: tri lattice n 4096, integer level per triangle, area A0 (1 + .05 n), level cost
kap/2 A0 (delta n)^2, exact per-triangle store, flux kept as a count, attempts alternate +1/-1; energy exact ~1e-5; disc/*.log)
- Threshold between amp .20 and .25 at EVERY wavelength (lam 6, 8, 12, 16; packet-core flux 5.3-5.7 step costs: no steps; 8.3-8.9:
  steps): an amplitude (local energy) threshold, independent of frequency = classical intensity threshold, as expected for
  instantaneous steps.
- Above it: many flicker steps (up/down pairs, 3e4-1.5e6), few triangles left off level 0 at the report, 0.1-4 % of the field held
  in levels + stores; the packet broadens (width 1.03-1.24). No persistent (diamond) level pattern at amp .25-.3.
-> frequency selectivity (photoelectric / Planck-like) needs a step with its own time (sustained pressure over a duration, or
level inertia), so only patterns whose period fits can drive it. Philip: triangles -> shock diamonds -> an emergent layout.

## Steps that progress over K ticks (discrete2d --K; discK/*.log; tri n 4096, 2 transits, dt .05 -> wave half-period of the
energy push ~5 lam ticks: lam 6/8/12/16 ~ 30/40/60/80 ticks)
Lowest amp with completed steps (K 1 / 10 / 30 / 100):
lam 6: .25 / .25 / .4 / none;  lam 8: .25 / .25 / .3 / none;  lam 12: .25 / .25 / .25 / none;  lam 16: .25 / .25 / .25 / none
-> once K approaches the push duration the threshold becomes frequency-dependent: short wavelengths (high frequency) need more
amplitude or cannot drive the step at all; K 100 (> every push duration) blocks all. A frequency CUTOFF, but on the high side:
slow patterns step, fast ones cannot (opposite of photoelectric, as cautioned). Store energy (larger than level energy) is the
field energy released by up-steps (larger area lowers flux energy), not a bookkeeping error: total exact ~1e-5.
Reading: plain accumulation gives a low-pass response; a photoelectric (high-pass) threshold needs the cell's own cycle
(resonance / a minimum switching rate), not a duration requirement.

## Pinch release and antenna (relax/pinch.py; pinchrun/*.log). Periodic triangular cell net (area pressure + edge tension, M 1),
large box (m 240 pinch, edge 120 away; m 160 antenna); cells lin / stiff (b 10, quartic) / levels (rest size in whole steps
delta .1, energy-continuous switching; drift ~3e-3). Philip: pinch is aphysical (puts energy in), but it should all leave the box;
alternatively a coarse antenna inducing a radio wave (how it is powered does not matter).
Pinch (width 4, core strain .04-.29):
- lin: one pulse, peak frequency .126 at every depth (set by pinch width), energy ~ depth^2, >99.8 % leaves. Classical.
- stiff: deeper pinch rings faster (core period 72 -> 8.5) and emits higher frequency (centroid .130 -> .161) and faster (1.43 -> 1.52);
  energy x90 for frequency x1.24: depth ties frequency to energy, but not E ~ nu. All leaves.
- levels: core rings at its own short period (~5-12) whatever the depth; emitted frequency FALLS with depth (.101 -> .077) and
  launches slower (1.43 -> 1.04); 1-5 % stays in the core (remnant, partly blocked dissipation).
Antenna (pulsating patch width 2, f .05-.6, displacement .02-.2):
- lin: power ~ amplitude^2 exactly; rises with f to a max near .4, drops at .5, ~zero at .6: the cell net has a hard maximum
  frequency (band edge ~.55 per unit cell spacing / unit time). Nothing above it propagates = a substrate UV cutoff (Debye-like,
  not Planck: it limits the mode count, energy per cycle is still continuous in amplitude).
- stiff: same at low amplitude; at large amplitude the cutoff moves up (f .5 amp .2: power x6.6 vs lin).
- levels: same as lin until cells start stepping (thresholds: f .15-.2 at amp .2, f .3 at amp .1, f .4 at amp .2); then
  radiated power saturates or falls (f .4 amp .2: 0.009 vs 0.16 lin): stepping cells choke and hold the drive. Weakly frequency
  dependent, lowest threshold near f .3.
Reading: the substrate supplies (1) a maximum frequency, (2) with stiffening, depth->frequency coupling, (3) with whole-step
sizes, remnants and a choked strong drive. No energy-per-frequency quantum yet; the lowest step threshold near f .3 is the
nearest thing to a frequency-selective receiver.
Philip: shock diamonds also recall gravitational lensing with divergence then rebound (12-16 lensing A/B/C: around, in, out,
rebounded). Reading: a diamond chain is a lens that overshoots and is re-focused by its context, again and again. A fixed lens
gives one focus (caustic) then divergence; a medium that rebounds (pressure-mediating) should give repeated focus nodes along the
path, spacing set by the mismatch. Test: plane wave through a compressed region held in the live cell net; frozen -> one focus,
live -> periodic nodes downstream?

## Stiffening + whole-step sizes combined (pinch.py --kind both; combo/*.log; antenna f .1-.45 x displacement .05-.3, pinch d .1-.8)
- Combined = whole-step alone to <1 %: the steps cap each cell's deviation from its nearest level at half a step (.05), where the
  quartic stiffening (b e^3) is negligible. Whole steps hide the cell's nonlinearity; stiffening never engages.
- Antenna first-step threshold: displacement .08 at every f .1-.35 (first 6 stepped = the cells touching the antenna: near-field
  strain, set by displacement not frequency); .05 at f .4-.45 (band edge: near field piles up). Radiated energy per cycle at
  threshold .022 / .037 / .050 / .058 / .055 / .044 / .034 / .017 for f .1 ... .45: rises then falls, not ~ f.
- Bulk stepping under strong drive (amp .25-.3: hundreds of cells) peaks at f .25-.3 (wavelength ~5 cells), falls toward the
  band edge: a preferred stepping band, set by geometry (wavelength vs cell / antenna size), not an energy-per-frequency rule.
- Pinch: same as whole-step alone (emitted frequency falls with depth .101 -> .078; remnant .3-5 %).
-> no Planck-like product from local cell rules in this 2D net: thresholds are local strain; frequency enters only through the band
edge and a geometric preferred band. If h is a product, its factors are not (cell stiffness, cell inertia, step size) alone.
Philip: "there is no such thing as 2d". All of today's live2d / discrete2d / pinch / antenna runs use a reduced neighbour
structure (triangles, 3 neighbours, line packets = endless sheets). Likely to survive: local-rule results (thresholds set by local
strain, whole steps capping the nonlinearity, a maximum frequency from cell spacing, remnants). Do NOT survive: anything that
depends on neighbour-path count -- spreading (1/r vs 1/r^2 energy), mode count vs frequency (2D ~ nu, full net ~ nu^2: Planck's
spectrum is built on that count), the geometric preferred stepping band, numbers. The Planck question has to be asked on the
full (Kelvin / 14-face) cell net.
Philip: a real radial wave needs 3 -- two planar and one spring-like vertical. In the full net each cell displacement has three
components: one along travel (compression, spring-like) and two across it (in the wavefront, planar). The pulsating (breathing)
antenna drives only the spring-like one; a radio antenna drives across travel (the two planar ones; EM carries no along-travel
part). Next: a dipole antenna (patch oscillating along one axis), split ring signal into along-travel vs across-travel parts,
each part's cutoff and power vs frequency.

## Full (BCC) cell net (relax/pinch3d.py: BCC points, tetrahedral cells with volume pressure + edge tension, m 48 = 221k points,
1.33M cells; run3d/*.log). Runs took ~11 min each (not 3): the 3500 s cap stopped 22 of 46 (levels f .3 d .3, f .5, f .7; all
pinches) -- not done.
Breathing antenna (along-travel, spring-like part only), displacement .075 x drive:
- power vs f: .15 1.5e-3, .2 3.6e-3, .3 9.5e-3, .4 1.37e-2, .5 8.2e-3, .6 8.6e-4, .7 1.1e-4, .8-1.2 ~1e-5 -> hard maximum frequency
  ~.45 per cube spacing per unit time (ring spectrum peak saturates at .41-.46 for any drive above it); below it power ~ f^2.4-3.
  Power ~ amplitude^2 (f .3: x9.0 for x3 amplitude; f .7: x8.9).
- whole-step cells: first steps at the same displacement (.05: the 24 cells touching the antenna, transient; held from .1) at
  f .2 and .3 -> threshold is local strain again, as in the reduced net. Energy per cycle at threshold (d .1): .073 (f .2), .127
  (f .3) ~ f^1.4 -- follows the radiation law at fixed displacement, not a quantum.

## Dipole antenna on the BCC net (pinch3d.py --dipole 1; run3d/dip_f*.log; m 48, displacement .0375 along z, ring r 8)
f:                 .1     .15    .2     .3     .4     .5     .6
power (1e-3):      2.3    5.5    10.3   19.4   34.0   15.3   1.45
across share:      .90    .89    .67    .41    .13    .10    .19   (ring motion energy across travel / total)
across peak freq:  .116   .129   .177   .272   .206   .177   .171  (along peak follows drive to .40-.46)
speeds (arrival, rough): along 1.6-2.0, across 0.9-1.4 at low f.
-> two branches, two maximum frequencies: across-travel (the two planar parts, radio-like) stops following the drive above
~.27 and carries <15 % of the ring motion beyond it; along-travel (spring-like) continues to ~.45. Below ~.2 a dipole radiates
mostly across travel (90 %), above the across cutoff only compression. Total power peaks at f .4 (along branch).
Caveat: an elastic cell net has an along-travel branch by construction; whether the substrate's spring-like part is this branch
(Philip: real radial wave = two planar + one spring-like) or an artifact of elastic cells is open.
Philip: the vertical spring was an idealisation of a local oscillator. -> not a propagating along-travel branch: each cell has its
own restoring cycle (frequency f0). Consequence for waves: f^2 = f0^2 + (c k / 2 pi)^2 -- a gap: below f0 nothing propagates
(evanescent, at any amplitude), above it it does; group speed -> 0 at f0. That is the frequency threshold (high-pass,
photoelectric-shaped) the step tests lacked, and the same relation as E^2 = (m c^2)^2 + (p c)^2 with the cell cycle in the mass
slot (12-15: "no mass term per se" -> here it is the local oscillator's cycle, not an added term; still an idealisation).
Test: tether each point to its rest site (k0, f0 = sqrt(k0/M)/2pi), dipole sweep across f0: below/above f0 radiated power,
ring frequency, speed; and whether whole-step thresholds then depend on f.
Philip: careful with pi, it's a trap. Restate the gap in counts: a cell has its own cycle of N0 ticks; a pattern whose period is
longer than N0 ticks cannot travel (it is held locally), shorter ones can, and travel slower the closer the period is to N0.
Measure periods (zero-crossing counts) and wavelengths (crest spacing in cells) directly; no 2 pi conversions in the report.
Philip: rather than a tether, a cell is like a particle locked in a magnetic field: it offloads perturbations to the background
and tries to keep its position. Differences from the tether: no anchor point (a tether to a fixed site is pinning -- red flag);
the lock turns a push sideways (no work), so a perturbation becomes circling at the cell's own cycle, which does not depend on
amplitude (cyclotron-like); the cycle has a sense (handedness from context). Expected on a net of such cells (gyroscopic
lattice): two branches -- one with a gap at the cell cycle (circling), one with NO gap whose period grows with wavelength squared
(slow drift, E ~ p^2, Schrodinger-like); the two across-travel parts split by sense (opposite circular polarisations differ).
Caveat: one lock axis = a preferred direction; per-cell lock axes from context (semi-stochastic) avoid that. Test: replace the
tether by a sideways (velocity-turning) lock, same sweep, compare.
Philip: the magnetic-lock analogy is somewhat of a tautology. Agreed: magnetism is itself a substrate disturbance (circulation),
so locking cells with it explains the substrate by its own product. Tether and lock both IMPOSE the cell's own cycle; the
running tether sweep is an idealised reference only. Non-tautological version: the cell's cycle comes from what it carries --
e.g. content circulating on its own faces (bond pattern) resisting deformation -- so the gap / drift branches would be outputs.
Philip: the point is that photons and EM waves are dissipation -- of a kind. -> a structure keeps itself by shedding perturbation;
what it sheds is the wave (one offload channel among several: radiation, resistive, Landau-like; memory h = offload quantum).
No lock needed: the holding IS the shedding. Planck reading: E = h nu as the size of one shedding event of an emitter whose own
cycle sets nu. Check: does a whole-step pinch remnant shed in discrete drops (one level per event), at the core's own cycle?
Philip: zero friction unless charge carriers are present; then there are things like Landau damping. Consequences for today:
(1) the vacuum net must carry waves without loss AND without dephasing; the relaxed (glassy) arrangement's coherent-share loss and
width ~ (kh)^3 happen with no carriers -> representation error, not physics (or: the vacuum arrangement is ordered / settles to an
equilibrium layout); (2) whole-step cells that absorb, choke the antenna and hold remnants act as carriers (matter-like), not as
vacuum; (3) a perfect lattice is lossless but dispersive -- dispersion is not friction, but its anisotropy is still an error.
Shedding check (2D whole-step pinch, depth .4 / .8, pinchrun/p_levels_d*.npz): no staircase. Stepped-cell count flickers in
groups of 6 (lattice symmetry), up and down, many cells at once (54-678); core energy leaves smoothly (.4: .59/.18/.07/.01 at
t 10/20/40/80; .8: .82/.16/.13/.04), not in drops tied to level events. Deep pinch keeps flickering to t 77 (slow-leaking remnant).
-> whole-step cells shed collectively and continuously, not as one-level emission events: no E = h nu-like unit here.
Philip: "you cannot model the discrete substrate, all we can do is a coarse approximation, as if continuous methods had a floor".
Re-read of today's Planck tests as floors on a coarse continuum:
- floor on size / amplitude (whole-step sizes): thresholds set by local strain; energy at threshold ~ f^2 x geometry. Observed.
- floor on energy (fixed epsilon per event): a fixed minimum regardless of frequency -> not Planck.
- floor on the count of state changes per cycle (action per cycle; 12-05 E = K nu): minimum shed per cycle ~ nu -> Planck form.
So the frequency-proportional unit follows only if the floor is on what is counted per cycle, not on size or energy. The open
question is which quantity the discrete layer floors; the cell-net runs cannot answer it, they only show which floor gives what.
Philip: the expectation is that there is a floor, and a continuous approximation is what we observe. -> observation already says
which floor shows through: field amplitudes look continuous (classical radio, any intensity), exchanges with matter come in
h nu per event (photoelectric, black body) -> the floor shows on exchanges per cycle between carriers and field, not on amplitude
or energy. Coarse model shape: lossless continuum (ordered net) + carriers whose exchanges with it are counted per cycle.
Test candidate: cavity (full net) + such carriers -> equilibrium spectrum; Planck form expected below the net's maximum
frequency (largely Planck's own derivation, so not new by itself); the new part is the deviation near the net's cutoff, which
would carry the floor's scale.
Philip: we don't even know where the floor is; guessed ~1e-44. -> the cutoff-deviation test is empty: if the floor is ~1e-44 s,
visible light spans ~1e29 floor ticks per period, gamma rays ~1e23; a quadratic representation error (kh)^2 is then 1e-58..1e-46,
invisible. What can still constrain the floor is anything that ACCUMULATES or is LINEAR: a linear-in-frequency speed error
(odd order) would be ~1e-23 for gamma rays and over ~1e17 s of travel give ~1e-6 s arrival spreads -- gamma-ray-burst timing
already rules that out near this scale. Today's ordered nets (Yee, BCC, FCC) and the relaxed one have no odd-order term
(centrally symmetric), consistent with that. Usable outputs are therefore relations that do not depend on the floor's location
(E = K nu form, symmetry requirements on the representation, ratios of counts), not deviations at the cutoff.
Philip: reversal is not observable. Wording fix: the property is not a reversal (no operation, no time reversal) but an arrangement
fact -- every neighbour relation of a cell has an opposite partner (centrally symmetric neighbour set), so a pattern travelling
one way and the opposite way crosses the same relations. Requirement stated that way: no direction-sided neighbour structure.

## Tethered cells (imposed cell cycle, IDEALISED REFERENCE ONLY; pinch3d.py --k0 .9 --per; run3d/teth_p*.log; BCC m 48, dipole)
Cell cycle N0 = 220.7 ticks (counted, uniform shift). Drive period / N0 -> radiated power (untethered at similar drive):
2.0: 2.7e-5 | 1.5: 3.0e-5 (untethered 2.3e-3, x77 less) | 1.2: 1.2e-4 | 1.0: 7.9e-4 | 0.8: 4.5e-3 (untethered ~1e-2) | 0.6: 1.3e-2 |
0.4: 3.0e-2. Patterns slower than the cell cycle are held (power down ~100x; what reaches the ring is the switch-on transient at
the ~.2 band, not the drive); faster ones travel; across-travel arrival slowest just above the cycle (speed .68 at .8 N0 vs
~1.1-1.2 elsewhere). Gap present, as expected for an imposed cycle -- shows what a carried cell cycle would have to produce;
says nothing about where it comes from (Philip: tether and magnetic lock are idealisations / tautology).

## Philip: zoom procedure (coarse may be rule based)
Take a coarse rule-based approximation, compute one dt (before/after known), e.g. one photon wavelength in a repeating box or a
wave closed on itself. Pick a point (centre), zoom in with a smaller dt, a few times, until the piece no longer looks like a photon
but is certainly part of it; then try to reproduce that piece with cells.
Notes: each zoom level is driven by the coarser one (its boundary = coarse before/after interpolated in space and tick) and must
restrict back to the coarse after (consistency check per level). A smooth field zoomed far becomes a near-uniform ramp changing by
far less than one count per cell per tick -> at the cell level it can only be a FRACTION of cells switching per tick (duty cycle,
12-05 time = face switching): the cell rule must place switches so block averages reproduce the ramp at every zoom (self-similar
requirement, independent of where the floor is). Crest (field max, no change) and node (field zero, fastest change) differ: do both.
Zoom chain built (zoom/zoom.py; crest.log, node.log): coarse = Yee eigenmode, 24 cells/wavelength, one coarse tick; 6 levels of
x3 (27 cells, tick/3, ends driven by the parent, all covering the same coarse tick).
- Chain consistent: shared nodes/ticks agree with the parent to 2.8e-10 (crest) / 3.5e-10 (node) at level 6.
- Deep piece: crest -> flat plateau (mean .99998, bend 7.5e-6 across the region, falls x9 per level, change 1.2e-5 per tick);
  node -> straight ramp (zero mean, rise 9.7e-3 across region, bend 6.8e-9, change 1.8e-4 per tick). Nothing photon-like left.
- Counts at level 6 (amplitude 1e2-1e6 counts; rules: round the increment / per-cell carry / context-chosen switch):
  every rule churns -- 50-100 % of cells switch per tick even where the net change is .001-.2 counts/cell/tick; error per cell
  ~4-7 counts at EVERY amplitude (fixed size, independent of amplitude), block averages better (carry: 9-block ~.6 counts).
  Rounding alone stalls below one count per tick (crest 1e2: no switching, stuck 0.38 counts off).
Reading: naive count leapfrog puts the rounding into the grid's own fastest pattern (cell-scale flicker of a few counts), so the
piece is right only on block average. A fixed-size count jitter at any amplitude looks like a floor fluctuation (candidate for
"bookkeeping" / zero-point-like; NOT established: these rules are naive). Wanted: a local count rule whose switching rate equals
the net rate (no churn) and stays consistent up the chain.
Philip: a photon is a structure; at the discrete scale it is expected to be basically washed out. -> the churn / fixed jitter is not a
failure: at cell scale there is ongoing activity, and the photon exists only as a slight bias in it, visible on block average.
Then the requirement is the bias carried consistently up the chain with jitter that averages away. Carry rule: per-cell 5.0 ->
3-block 1.7 -> 9-block 0.6 counts (x3 per x3 block = ~1/block, faster than independent noise 1/sqrt(block)): the jitter is
anti-correlated cell-scale flicker that cancels under averaging; the context rule falls slower (7.4 -> 3.7 -> 2.1, ~1/sqrt).
Next check: run the count piece longer and confirm the jitter stays bounded (no growth) and the block-average bias keeps
matching the parent levels.
Philip: but it's still real. -> washed out at cell scale does not mean absent or merely statistical: the bias is a real feature of
the cells' activity (a definite pattern in which cells switch when), just not readable from any one cell. Test wording: the
photon is the arrangement of switches whose block averages give the ramp, not the average itself.
Philip: moving the zoom window around enough, structure should reappear. Done (zoom/sweep.py, sweep_A1e2/1e3/1e4.log): 24 windows
across one wavelength, level 5 (window 4.6e-3 wavelengths, 243 ticks = one coarse tick), carry rule. Window means of the counts
trace the wave exactly (corr 1.000000, max diff .02-.07 counts at amplitude 1e2-1e4); change over the coarse tick traces the
slope (corr .9993-1.0000, max diff .4-.7 counts); spread within a window rises from ~1 at crests to ~9 counts at nodes (A 1e3).
Switching activity follows |change| only weakly at low amplitude (corr +.48 at 1e3; churn floor), strongly at 1e4 (+.99).
-> each piece alone is plateau / ramp + flicker; the photon reappears across pieces. (Column "switches per tick" = summed count
changes over the 25 cells, not a fraction.)
Philip: we might need to do it piecemeal. -> next: tile contiguous windows (neighbours share their joining cells), realise each in
counts independently, check the joins agree and the stitched counts give the wave without seams.
Piecemeal (zoom/tile.py, tile_s0.25.log): stretch of 9 tiles x 27 cells at level 4 (1/8 wavelength, 81 ticks = one coarse tick),
each tile realised in counts alone (own remainders), knowing only its neighbours' overlap cells from the previous pass; outer
ends from the coarse wave; joins start frozen. Passes: error 70 counts (pass 1) -> 2.8 (17) -> join mismatch 0 and stitched counts
IDENTICAL to the one-piece run from pass ~24 on (rms 1.64 counts per cell, 27-block .15; amplitude 1e2 also exact). Step between
neighbours at joins 3.569 vs everywhere 3.565: no seam. Settling takes ~2.5 passes per tile (the join history must travel across
the stretch). -> pieces done alone and joined only through their shared cells settle on one consistent whole, exactly.
Philip: a photon could have some tiny structure in the centre, like a ball; likely unprovable either way. -> agreed: the zoom chain
shows the coarse layer fixes only block averages; anything below that leaves no trace unless it changes something counted at the
coarse level. Coarse footprints any inner structure must give: two polarisations, spin +-1 (handedness), one exchange per
cycle (h nu), no rest share. A central structure is admissible if it yields those, unobservable otherwise.
Philip: at the discrete scale we don't know what a photon's structure is; the wave could be a product. -> the zoom chain ASSUMED a
wave at the coarse level and pushed it down; it showed the coarse wave fixes only block averages, so many discrete structures can
give the same wave (many-to-one). Tested so far: one candidate (distributed bias in the cells' switching). Others: a compact
cycling object whose passages, accumulated, give the wave (single photons arrive as point-like clicks; interference fringes build
up over many arrivals -> the wave as a product of many events). Test idea: compact movers (12-13 swap-rule 2-site mover or similar)
carrying a cycle count, many of them / many passages through two paths -> do accumulated block averages give the wave and its
interference, and what must the mover carry for that?
Philip: maybe it's tiny Mach diamonds? -> photon = compact structure moving through its context, the periodic (wave) pattern =
its diamond chain: a product of the mismatch between the two. Conditions: diamonds need the flow faster than the context's own
signal speed; if the photon moves at c that speed must be a slower one -- in our nets the across-travel speed (~1.2 vs along ~1.8,
ratio ~1.5) is a candidate. Checks: (1) a compact disturbance driven through the 3D net between the two speeds -> does it trail a
periodic pattern; (2) spacing vs strength: Planck needs stronger (more energy) -> SHORTER spacing; jets do the opposite (spacing grows
with pressure ratio) -> a sharp test of the picture.
Philip: that's cyclic -- rotating. -> rotating diamonds: the chain twists, a helical pattern. That supplies the coarse footprints at
once: the cycle (one twist per period -> per-cycle count, h nu), handedness (two senses = spin +-1 = the two circular
polarisations), no rest share if it only exists while moving. Swirling jets do form helical diamond / precessing structures.
Test: compact disturbance driven through the 3D net with a swirl (left / right / none) between the across and along speeds ->
trailing pattern helical? spacing vs strength and vs swirl; do the two senses differ only in handedness?

## Swirling compact mover in the BCC net (relax/mover3d.py; relax/mover/*.log; m 48, inward push + swirl, width 1.5, 30 spacings)
- No repeating diamond chain at any speed (1.0 / 1.5 / 2.2, i.e. below, between and above the across/along speeds). Trails: squeeze
  fades within ~10 spacings; twist goes one way just behind, reverses ONCE, then decays (v 1.5: +.60 at 4.5 -> -.20 at 8.5 -> ~0 by 20).
- The twist reversal sits at ~5.5 / 7.5 / 11 spacings behind for v 1.0 / 1.5 / 2.2 = a fixed ~5 time units after passage: a local
  recoil of the twisted cells, not a spacing set by speed or mismatch.
- Left and right swirl: exact mirror images (same magnitudes, opposite sign) -> handedness only in sign.
- Symmetric drive keeps the response symmetric (helix part ~1e-15); strength 2 gives a slight one-sided part (0.6 % of squeeze, net
  nonlinearity), no helix.
Reading: a point mover in a uniform elastic net leaves one rebound, not diamonds. Jet diamonds come from the jet's EDGE: expansion
waves reflect off the boundary with the ambient and refocus, repeatedly -> needs a column with an interface between two contexts
(confined flow vs ambient), not a lone mover. Next if pursued: a channel/column (cells inside differing from outside, e.g. stiffer or
pre-squeezed core) carrying the swirling mover; look for repeated refocusing and the spacing's dependence on strength.
Philip: something there -- a kind of pressure system that cycles. Reading: the photon as a self-contained cycling pressure system
(squeeze <-> release, rotating), whose own edge supplies the interface jet diamonds need (like a cyclone's eyewall / vortex ring:
the structure makes its own boundary with the context). The fixed ~5-time-unit recoil seen behind the mover is the context's own
cycle; a self-sustaining version needs the cycle to refocus itself instead of fading.
Philip (on the 12-16 lens delay): if there is a local divergence in creating the diamond, it could be cell-size connected. ->
self-made edge candidate: the moving pressure system changes cell sizes along its path; cell size sets local speed (lens: delay and
bending x2 when size and tick change together), so the squeezed/expanded cells bend and delay its own waves back toward the path =
self-refocusing, no imposed column. Needed in the coarse net: a SIGNED size->speed link (current stiffening b is even: speeds rise
for squeeze and stretch alike). Next: odd volume term U = kV V0 (e^2/2 + a3 e^3/3) -> stiffness 1 + 2 a3 e (sign of a3 picks
whether bigger cells are faster or slower); swirling mover in a uniform net with a3 +/-: does the trail refocus (repeat)?
Philip: local cell increase matching the time cost; it could even be the reason for the cycle. -> the link built: cell inertia
= 1 + a x (mean volume change of its cells) (bigger cells cost more time when a > 0; impedance not matched yet: stiffness unchanged),
exact Hamiltonian form (p-form leapfrog incl. the d(inertia)/d(position) term). Cycle reading: squeeze -> cells shrink -> faster
-> overshoot to stretch -> cells grow -> slower (time cost) -> pulled back: a size<->time loop whose period is set by the link,
not by an imposed tether; the cycle and the refocusing edge could be the same mechanism.
Philip: for a diamond to form there needs to be some difference -- like the reason for a speed of sound at all. -> a signal speed
exists because response takes time (inertia/tick vs stiffness); diamonds need the pattern to outrun the medium's local signal
speed. A photon moves at c, so it needs a local speed below c: the size->time link supplies it (bigger cells cost more time ->
locally slower), so the pattern at background c is locally "supersonic" where it has grown cells -> diamonds. The difference is
cell size along the path, made by the pattern itself.
Philip: why a photon might cause a local cell increase whereas a proton causes a decrease is unknown. Readings (open): (1) motion
state: an open pattern moving at c leaves expansion behind it (wake), a closed locked one draws in (like a low-pressure core);
one rule, sign set by open vs closed; (2) two different processes. Check available now: with ONE link (fixed sign of a), does a
moving swirl grow cells along its path while a held (non-moving) swirl shrinks them? If yes, the sign is a product of motion.

## Swirling mover inside a column (relax/column/*.log; v 1.5, column radius 3/5, cells inside x0.25 (speeds x0.5) or x4)
- Soft column (mover outruns the inside signal speed, not the outside): the trail now REPEATS: squeeze sign pattern e.g.
  ---------+++++--------++--- (s 1): 2 squeeze/stretch alternations along 26 spacings, vs one recoil in the uniform net.
  Full-cycle spacing (zero crossings; few crossings, rough): s .5 13, s 1 10, s 2 9.3; with stiffening b 10: 10.7 / 9.3 / (2.7,
  pattern broken). -> spacing SHORTENS with strength (Planck direction; jets do the opposite). Radius 3: spacing ~10 vs jet rule
  1.22 D sqrt(M^2-1) with D 6, M = 1.5/0.9 -> 9.8 (striking, may be coincidence); radius 5: one cycle only, 7.3 (rule 16: no).
- Twist repeats at ~2x the squeeze spacing (18-22 vs 9-13): the twist travels at the slower across speed.
- Stiff column (x4): tiny rapid alternation every ~2.9 spacings (different thing, lattice-scale).
- No helix (symmetric drive). Swirl on/off: same squeeze spacing (10).
-> an edge between two contexts makes the repeating chain. Next running: uniform net with the size->time link (a +/-2), v 1.2/1.5/
1.8, and a held swirl (v 0) for the sign question (link/*.log).

## Size->time link in a uniform net (relax/link/*.log; inertia 1 + a x mean volume change; swirl + inward push, s 1)
Partial (v 1.2 and two held runs still running at 20:15). Mean cell volume change along the trail (r_perp < 2.6) / at the swirl:
- a +2 (bigger cells cost more time): moving v 1.5 +1.8e-2 / -0.20; v 1.8 +1.7e-2 / -0.15; HELD (v 0) -1.3e-2 / -0.20.
- a -2: moving v 1.5 -5.4e-2 / -0.19; v 1.8 -5.0e-2 / -0.13.
-> with the "bigger cells cost more time" sign, the SAME swirl grows cells along its path when moving and shrinks them when held:
the photon/proton sign difference as a product of motion (Philip's reading 1) -- pending the no-link moving control (a 0, v 1.5,
running) to rule out a plain wake effect.
- Trail shape a +2 v 1.5: ---++----------+++++++++ (one alternation, then a long grown-cell stretch = the start of a self-made
  channel); no repeating chain yet within 30 spacings. Energy vs drive work within 1-4 % (variable-inertia integrator).
Complete (all runs finished): trail volume change (r_perp < 2.6), moving v 1.2 / 1.5 / 1.8 | held:
- a +2 (bigger cells slower): +1.75e-2 / +1.78e-2 / +1.69e-2 | -1.31e-2
- a 0 (no link, control):     (v 1.5) -1.21e-2              | -1.47e-2
- a -2 (bigger cells faster): -6.5e-2 / -5.4e-2 / -5.0e-2   | -1.70e-2
-> the control rules out a plain wake: without the link a moving swirl shrinks its trail like a held one. Growth along the path
appears only with motion AND the "bigger cells cost more time" link, at all three speeds; held swirls shrink cells in every case.
Within this coarse model: one rule, sign of the size change set by open/moving vs held (Philip's reading 1 supported, not proven;
the link sign is chosen, not derived). The grown stretch behind the mover (a +2 v 1.2: ----------++++++++++++-++++) is a
self-made channel; whether it refocuses into a repeating chain needs a longer path (> 30 spacings).

## Handover summary (moved from agent.md, 2026-12-21)
## A-15. 2026-12-18 (exp/2026/12/18/status.md; code cycles/, reps/, cyl/, relax/)
- Framing (Philip): nets are coarse continua with a floor, never the substrate; what we observe IS the continuous approximation;
  floor location unknown (guess ~1e-44) -> no cutoff deviation is observable; usable outputs are floor-independent relations
  (E = K nu form, symmetry of the representation, ratios of counts). No "2D" (reduced neighbour structure: local-rule probes
  only). Careful with pi (state cycles as tick counts, wavelengths as cell counts). Photons/EM waves = dissipation of a kind;
  zero friction in vacuum, damping (Landau) only with carriers. "Collision" = interaction. Magnetic-lock analogy = tautology.
- Representation error (reps/): equal density, speed error at kh .25 Yee -0.16 %, Kelvin -1.0 % (+0.44 % polarisation split, 1
  extra branch), FCC -0.19 % (3 extra branches); error = a1 (kh)^2 + ..., a1 = alpha + beta sum n_i^4 (l0 + l4); l4/l0 Yee .29,
  FCC .19, BCC .15. No odd-order (linear) term in any (centrally symmetric neighbour set) -- required by gamma-ray-burst timing.
- Lloyd (pressure mediation) from random points stalls in a glass (G 0.9 % above BCC); its spectrum: isotropic, but dephasing
  width ~ (kh)^3 with no carriers -> representation error (vacuum must not dephase).
- Two-pattern live 2D (relax/live2d.py: cell positions + bond/flux pattern): exchange ~ amp^2, breaks superposition; a balancing
  amplitude holds a packet (M 5 amp .2: overlap .64 after 6 transits vs frozen -.04); only E/k and the frequency ratio matter.
  No E ~ nu (balance energy rises with wavelength).
- Floors tested (discrete2d.py, pinch.py, pinch3d.py): whole-step sizes -> amplitude (local strain) threshold at every
  frequency; steps progressing over K ticks -> LOW-pass (fast patterns cannot drive them); stiffening + steps = steps (steps cap
  the strain); shedding of a stepped pinch is smooth/collective (no per-level drops). Reading: floor on size/amplitude ->
  strain thresholds; floor on energy -> fixed minimum; only a floor on counts per cycle gives E ~ nu; observation (continuous
  amplitudes, h nu exchanges) says the floor shows on carrier-field exchanges per cycle.
- Full BCC net (pinch3d.py, 221k points): hard maximum frequency ~.45 (per cube spacing per unit time); breathing source power
  ~f^2.4-3 below it; dipole: across-travel (radio-like) branch ceiling ~.27, 90 % of ring motion below f .2; along-travel to .45.
  Tethered cells (imposed cell cycle N0 221 ticks, reference only): drive slower than N0 held (~100x less power), faster
  travels, slowest just above N0 (gap as expected; source of a cell cycle still open).

2. 3D linking (link3d/link3d.py validated; live3d.py = Kelvin lattice + count-keeping bond capacity + exact band): linked
   = mirror = unlinked, all spread; band builds a centre peak (inward summing) but holds energy, not content; helicity kept
   while spreading. B (loop inertia) response + D+B seed (liveB/): holds ~7x longer early,
   all disperse by t 50; linking gives no extra hold. Missing: flux carriers that make changing linking cost energy at the
   floor scale (reconnection barrier) -- merge with item 5 (reconnection with carriers).
   Imposed carriers (carrier3d.py, dJ/dt = wp2 E): hold ANY flux flat to t 200 (linked .55, toroidal .66, poloidal .44 in
   a ball), kicks change nothing -> carriers = imposed core in 3D. Content-made carriers (live3d.py --sJ, liveJ/): no
   better than background, stronger feedback runs away. 3D line PARKED. Day pattern: imposed holders hold anything,
   content-made replacements fade or run away; missing = a structure cheaper than its spread content (bound state below a
   threshold) -> discrete-layer rule, not more coarse response forms. Discuss with Philip before new builds.
   12-18: discussed strong = no out path (closed self-cycle under the automaton rule), weak = handed change between locked
   forms, omnibalance fractal/planet-like. Swap-rule pattern search (exp/2026/12/18/cycles/): exact costless 2-site mover;
   k 24 droplets hold only in a cold vacuum, exact cycles only when the halo wraps the box; any ambient melts them.
   No-free-single rule (nofree.py): evaporation unit moves to 2-3 site pieces, same threshold -> fixed local departure cost
   always melts. NEXT (discuss): departure cost growing with separation (a conserved count that must stretch, breaks only
   by pair creation) = confinement/strong analogue.
   STOCK-TAKE 12-18 (status.md): field-layer successes (photon, Larmor, Casimir, c from counts) are Maxwell on the
   lattice (inputs), not automaton results; automata gave only Ohm/Kirchhoff, Saha, a pair mover. e0/u0 not settled
   (inputs, independent dials, unread flat modes). PARTICLE LINE PAUSED. NEXT: automaton field layer (wave with 2
   polarisations, then induction/inertia) in a large cylinder (R 100, H 500, room to double).
   12-18 later: see A-15. Open next (discuss): coarse model = lossless ordered continuum + carriers whose exchanges are counted
   per cycle; ordered vacuum layout (quasicrystal/equilibrium; shock-diamond-like emergent layout?); lensing rebound test (frozen
   one focus vs live repeated foci); cell cycle from carried content (not imposed); unfinished: 3D pinches, 3D step thresholds
   at f .5/.7.
   Late 12-18 (status.md): zoom chain (zoom/: coarse wave -> 6x3 zoom, consistent to 3e-10; deep piece = plateau/ramp; counts
   churn, photon = real bias visible on block average; window sweep recovers the wave; piecemeal tiles settle exactly, no seams).
   Philip: photon structure unknown at discrete scale, the wave may be a product; maybe tiny ROTATING Mach diamonds = a cycling
   pressure system. Swirling point mover (relax/mover3d.py): one recoil (~5 time units), no chain -> diamonds need an edge/
   interface. Column (soft core): trail repeats, spacing shortens with strength (13/10/9.3; Planck direction, jets opposite).
   Size->time link (inertia 1 + a x volume change; relax/link/): with bigger cells slower, a MOVING swirl grows cells along its
   path (+1.7e-2 at v 1.2-1.8) while held (or no link) it shrinks them -> photon-grows / proton-shrinks sign as a product of
   motion (supported in the coarse model, link sign chosen). Next: longer path (> 30 spacings) -- does the self-made grown channel
   refocus into a chain; matched impedance (stiffness / (1 + a e)); off-centre/precessing drive for a helix.
   (2D scalar rings carry no helicity.) Earlier 3D trap notes: held leak l8/l14/l20 4.8e-5/1.6e-5/5.1e-6 (128^3).
