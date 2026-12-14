# 2026-12-14

## Discussion: alpha, Rydberg, c, eps0 / mu0 (memory updated)
- Ry = 1/2 alpha^2 m c^2 (v1 = alpha c, virial, closure n -> 1/n^2); c appears only via units (SI eps0 = 1/(mu0 c^2)); unit-free:
  Ry / mc^2 = alpha^2 / 2. SI and Gaussian are human; c is real as a relation (finite propagation), its number is units.
- Philip: no "local observer"; relative variance of c unprovable outside the discrete scale, but GR corrections show something
  varies between contexts -> relative c(x) (index n ~ 1 + 2GM/rc^2) is a legitimate reading; must carry the full factor 2.
- Philip: c is a product; eps0 circular (SI defines it from c, mu0), points to a rotation / operation; break it into parts.

## eps/split.py: the lattice photon's c from counts (12-07 bloch.py Kelvin lattice gauge, E on 8 bonds, B on 24 plaquettes per cell)
- Uniform per-bond capacity eps and per-plaquette inertia mu: c^2 eps mu = 1.5 exactly, all directions (scaling).
- The 1.5 from incidence geometry alone: c^2 = (sum over plaquettes of A A^T) / (sum over bonds of l l^T), per cell, both isotropic:
  bonds 8 x |l|^2 0.75 -> 2 I; plaquettes = 12 planar (|A|^2 0.5) + 12 skew (non-planar, true vector area |A|^2 0.25) -> 2 I + 1 I
  = 3 I; c^2 = 3/2. (First count with naive edge-cross areas gave 2: skew plaquettes need the true vector area.)
- Weighting the two plaquette classes differently: measured c matches the weighted-tensor prediction to 4 digits in [100], [110],
  [111] (e.g. skew-only 0.7141); each class is isotropic by itself.
Reading: c = sqrt( (loop area count / loop inertia) / (bond length count x bond capacity) ). eps0 splits into per-bond capacity x
bond length count (and the 4pi surface normalisation in Coulomb's law); mu0 into per-loop inertia / loop area count; no circle.

## Casimir on the lattice (casimir/casimir.py; WallBoundary(like=...), Philip: walls may be idealisations, glass/iron/...)
Slab of N cell layers of the 12-07 lattice photon, periodic in-plane (M^2 midpoint k-grid), exact spectrum per k; E(N) = sum of
omega/2 (unit floor per mode -- what plays hbar is open: candidate = the base band's never-empty floor = offload step).
Wall kinds: conductor (bonds beyond frozen, boundary loops kept), magnetic (loops crossing the wall removed).
- conductor|conductor: fit C3 converges in M (0.32 at M 16 -> 0.95 at 32 -> 1.006 at 48-128) to -pi^2 c/720 with c = sqrt(3/2):
  attractive, continuum coefficient; fit spread 0.96-1.01 by N set (offset/C5 trade-off).
- magnetic|magnetic: 1.003, attractive.
- conductor|magnetic (Boyer 1974: repulsive, 7/8): repulsive; local second-difference coefficient N 10-22: +0.91 +0.91 +0.83
  +0.99 +0.69 +1.13 +0.67 (mean 0.875; alternation = in-plane grid noise at large N); conductor|conductor same estimator mean 0.955.
Reading: the lattice reproduces ideal Casimir (sign, magnitude, Boyer repulsion) with no regularisation: finite mode count; the
force depends on the wall kinds -> walls are participants. Next: finite-response walls (glass = wall layers with own capacity;
iron = high inertia + conductor) -> Lifshitz-like dependence on the wall/vacuum contrast = survivor test for capacity/inertia.
Planned (Philip): JeansCube -- cubic cavity of WallBoundary walls with a hole and a detector outside: mode count nu^2 -> lattice
cutoff (UV), thermalisation only with participating walls, hole as participant (long wavelengths suppressed).

## Finite-response walls (casimir/lifshitz.py, lf_*.log): WallBoundary(like, eps, mu) layers 16 cells thick, conductor beyond,
M 64, local second-difference coefficient at gaps 5-11 vs continuum Lifshitz (constant eps, mu half-spaces; dblquad):
- glass (eps 4): -0.132 to -0.142 (Lifshitz -0.132), flat in gap.  glass10 (eps 10): -0.277 to -0.289 (Lifshitz -0.278).
- dense (eps 100) | iron (mu 100): REPULSIVE +0.350 (gap 5) -> +0.411 (gap 11), Lifshitz +0.459.
- glass | iron: REPULSIVE +0.140 -> +0.169, Lifshitz +0.180.
Dielectric pairs match Lifshitz to 2-5 %. High-index walls (eps mu 100 -> wave speed c/10 inside) approach from below as the gap
grows: wavelengths inside them are 10x shorter, so at small gaps they are under-resolved on the lattice (deficit 0.039 -> 0.011
for glass|iron from gap 5 to 11). Consistent with a resolution correction that shrinks; not yet shown at larger gaps.
Estimator bias: d^5 x second difference / 12 reads high vs the true coefficient by ~7 % at d 6, ~0.7 % at d 20 even on exact
continuum values; compare lattice and continuum through the same estimator (profile.py does). Same-estimator continuum at d 13/19:
glass|glass -0.134/-0.133, glass|iron 0.182/0.181, dense|iron 0.466/0.462.
Larger gaps (lfL_*.log, W 12 or 16, M 80): gap 13: glass|iron 0.172 (W 12) / 0.163 (W 16), dense|iron 0.445, glass|glass control
-0.160; gap 19: 0.210 / 0.223, 0.359, control -0.192. The control is off by 19 % (13) and 45 % (19): in-plane grid noise is
amplified by d^5 in the estimator (~1e-8 noise -> ~10 % at d 19), so large-gap values are noise-limited. dense|iron at 13 (0.445
vs 0.466) is within the noise of continuum, consistent with the small-gap deficit being resolution; not proven. A fit over many
gaps or much larger M is needed beyond gap ~12.

## Charge-profile walls (casimir/profile.py: WallBoundary(eps_bg, mu_bg, charges=[Population bound/free], circulation=[...]);
imaginary-frequency sum (1/2pi) int dxi ln det(1 + M(i xi)^-1 K / xi^2), checked vs eigen-sums (-0.139 vs -0.137 at gap 6);
continuum Lifshitz through the same estimator. W 12, M 48, gaps 6-10, lattice / continuum:
- metal (free, plasma, omega_p 1 -> plasma wavelength 7.7 cells): -0.407/-0.420 (6) ... -0.532/-0.539 (10): 1.4-3 %, rising toward
  the conductor limit with gap as the continuum does.
- metal_drude (loss 0.1): -0.349/-0.359 ... -0.444/-0.448: 1-3 %; weaker than plasma by ~15 % even at zero point (loss 0.1 is large).
- glass (bound, omega_0 1, static eps 4): -0.129/-0.132 ... -0.137/-0.132: within 2-3 %.
- iron (metal + circulation population, static mu 100, rate 0.05): -0.170 -> -0.139 vs -0.252 flat: FAILS, and worsens with gap.
  Likely cause: a magnetic metal's skin depth c/(omega_p sqrt(mu)) = 0.12 cells, below the cell, at every gap -> not representable;
  the profile's own internal scale must be resolved (or coarse-grained as a surface impedance). Check: mu 10 or omega_p 0.3 (skin
  depth 0.4-1.2 cells) should agree. Not run yet.
Twist averaging (tw_glass_s1-8.log, W 12, M 80): gap 13 all twists -0.157..-0.162 (sd of mean 0.0008) -> systematic, not
in-plane noise; gap 19 -0.193 +- 0.009. Cause found: the reference. The simulated wall is a 12-cell glass layer on a mirror (the
backing conductor shows through glass); continuum layered Lifshitz (glass W on a mirror, same estimator): W 12: -0.143 (6),
-0.142 (10), -0.146 (13), -0.163 (19); W 16: -0.142, -0.138, -0.140, -0.149; half-space -0.142, -0.136, -0.134, -0.133.
Lattice vs layered: W 16 gaps 5-11 match; W 12 gap 13 -0.159 vs -0.146, gap 19 -0.193 vs -0.163: residual 0.013 / 0.03 =
resolution + remaining in-plane domain. Philip: noise can mean too small a domain -- here both directions (in-plane periodic images,
normal: the wall's backing is a participant).
Running: iron_real (mu 100 only below rate 1e-5: should equal metal), iron_res (omega_p 0.3, mu 10: skin depth 1.3 cells),
metal_slow (omega_p 0.3 alone, its control).
Iron checks (pf_iron_real, pf_iron_res, pf_metal_slow): iron_real (mu 100 only below 1e-5) = metal to 4 digits (-0.407 ... -0.532):
magnetism invisible at zero point, as for real iron (shows only in the thermal zero-frequency term). iron_res (omega_p 0.3, mu 10,
skin depth 1.3 cells): lattice -0.168 ... -0.200 vs continuum -0.172 ... -0.203 (1-3 %); its control metal_slow -0.174 ... -0.253 vs
-0.177 ... -0.253. The magnetic population lowers the attraction (-0.200 vs -0.253 at gap 10) on lattice and continuum alike.
-> the iron failure was resolution: an electron-set length (skin depth c/(omega_p sqrt mu)) below the cell is not representable; at
>= ~1 cell the lattice reproduces Lifshitz. Philip: iron's properties are downstream of electrons -> wall profiles carry electron
structure; below-cell electron scales need resolving (surface refinement) or a derived surface rule.

## JeansCube stage 1: closed-cavity mode count (jeans/modes.py, modes_11_12_13.log)
Closed conductor cavity on the 12-07 lattice (bonds with both ends inside kept, loops touching them kept), dense spectrum.
- 7x8x9 and 11x12x13: total oscillating modes finite (2142, 8250); top 4.899 = sqrt 24 (= bulk top): UV cutoff by construction.
  Box minus V x bulk count at the top: +126 / +330, ratio 2.6 vs surface-area ratio 2.48 -> surface term. Low omega: N(omega)
  follows V_eff omega^3/(3 pi^2 c^3) with V_eff between interior (L-1)^3 and full L^3 (wall position O(1/2) cell, as in Casimir).
- Bulk density of states (Bloch, 24^3 k): per cell 2 static, 2 photon branches (0.28-3.97), 4 gapped branches (3.55-4.90).
  Photon density vs continuum w^2/(pi^2 c^3): 0.018/0.020 (0.6), 0.055/0.054 (1.0), 0.126/0.106 (1.4), 0.362/0.262 (2.2),
  0.979/0.488 (3.0), 1.899/0.626 (3.4, van Hove pile-up near the zone boundary), cut at 3.97. -> nu^2 law at long wavelengths,
  lattice excess from ~lambda 5 cells, hard cutoff. Above it the gapped bands (2x the photon count) -- for any equipartition they
  would hold most of the energy: a reservoir that a black-body test must account for (or the coarse model must exclude).

## JeansCube stage 2 (jeans/cube.py, cube_h{0,2,4,8}.log): cavity 20x21x23, conductor walls, hole h x h on +x, sponge outside,
broadband seed (omega ~0.5-3), ring detector radius 12, t 600.
- Closed (h 0): nothing reaches the detector (exactly 0); cavity energy steady 0.530 -> 0.5295 from t 200 (initial rise = E -> E+B
  sharing). Leak-tight walls confirmed.
- Leak rate: h 2 1.8e-5, h 4 2.65e-4, h 8 9.6e-4 per unit time: h4/h2 x14 (small-hole regime), h8/h4 x3.6 (~area, x4).
- Transmission vs omega (detector/cavity power, arbitrary norm): h 2: 2.6e-6 (0.25), 9.1e-5 (0.5), 3.9e-4 (0.75), 3.4e-3 (1.0), then
  flat ~3e-3 to 1.5, falling above: steep long-wavelength suppression (local slopes omega^3.6-5, Bethe small-hole omega^4) up to
  lambda ~ 2-3 h. h 4: rise only 0.25 -> 0.5, flat above; h 8: nearly flat. The cutoff moves to longer lambda with the hole: the
  hole filters as a participant.
- Angle (ring at 12, not far field for h 8): lowest band falls smoothly 0 -> 90 deg by x15 (h 2), x11 (h 4), x8 (h 8) (dipole-like
  small-hole emission); higher bands broad/noisy, no clean fringes (needs a farther detector).
- Cavity spectrum first vs second half: same shape (linear walls; no redistribution) -> the no-thermalisation control holds.
Next: stage 3 needs participating walls (amplitude-dependent cycles); far-field detector for diffraction; threshold receivers.

## JeansCube stage 3a (jeans/thermal.py, th_*.log): closed cavity 18x19x21, 14400 wall elements on the first bond layer: store
fills from the field (intake |E|^p x gamma, exact ledger), fires a packet of h x own rate into its own cycle (rate 0.3-0.6, random)
which couples back to the bond (current, both ways). Seed broadband 0.5-3. Ledger: constant +6 % offset (start counted before B),
no drift over t 2000.
- p 2: field 12.8k -> 0.55k, element cycles 22.2k, stores 3.3k; cavity spectrum at t 2000: 98 % in 0.25-0.75 (own rates), < 0.2 %
  per bin above 1 -> one-way down-conversion: everything piles into the "infrared", no black body (as predicted).
- p 3 ("sphered" intake): same direction, slower (t 2000: 74 % in 0.25-0.75, ~25 % still in 1-3).
- h 0.3 (smaller step): 3.6x the fires, same end state.  Coupling 1.0: field keeps more (1.3k), peak shifts to 0.5-0.75 (self-field).
Energy ends mostly in the element cycles (85 %): they hold, the field drains. Next (3b): reverse paths -- exchange between
neighbouring elements (wall heat), absorption at own rate already present (coupling), up-combination of stored energy; then test
independence from start spectrum and rate spread (Kirchhoff). Philip: nucleon intake may be "sphered" or "toroided" (axis ->
orientation-dependent intake): variant pending.

## JeansCube stage 3b (jeans/thermal2.py, t2_*.log): elements with capacity 3 (headroom-gated intake), cycles at 1-4 x own
rate (fullest store fires the highest affordable), neighbour exchange opened above 0.5 capacity. Closed cavity, t 3000.
Caveat: the hot-wall start clipped stores at capacity -> its total is ~10 % lower than cold (18.9k vs 21.3k incl. +6 % offset).
- Not equilibrated by t 3000: the field still drains into the walls in every start (cold 768 -> 439, hot 472 -> 343, half 566 ->
  378 from t 1400 to 3000); wall content 0.48 / 0.43 / 0.46 of capacity.
- The early high-harmonic glow (2-3) dies out in all; spectra move toward a common form (low peak at the own rates + a hump at 1-2,
  nothing above ~2.5) but are not equal at t 3000 (0.25-bin share 0.40 cold, 0.32 hot, 0.60 half).
- Different wall rates (0.5-0.9): the low peak sits at ITS own rates (0.5-0.75 bin 0.27, 0.25 bin 0.02) -> the cavity spectrum
  follows the wall material: Kirchhoff universality FAILS in this rule. Reason by construction: intake is broadband (any frequency,
  |E|^p) while emission is at the own lines -> absorptivity != emissivity, no detailed balance. Survivor criterion found: an
  element must take in where it gives out (intake shaped like its own cycles), else no universal cavity spectrum.
- The field ends holding ~2 % of the energy: walls (capacity 43k) dominate.

## JeansCube stage 3c (jeans/thermal3.py, t3_*.log): intake ONLY through own cycles (resonant, 1-4 x own rate), cycles drain
linearly (0.005) into the store, store fires h m w0 packets back into its cycles (round-robin over affordable m), neighbour
exchange above 0.5 cap. Equal totals for cold/hot starts (fixed). t 4000. Ledger: +0.5 % (cold) to +3..7 % (hot, wobbling, not
monotone -> likely staggered E/B + x/v energy measure, not a leak; unchecked).
- Rates 0.5-0.9 (lines up to 3.6, cover the whole cavity band): cold and hot starts CONVERGE: field 320 vs 367, store 6246 vs 6225,
  spectrum peak 0.5-0.75 bin 0.68 vs 0.80, nothing above 1. Zeroth-law-like end state independent of the start: first pass.
- Rates 0.3-0.6 (lines only up to 2.4): cold start keeps 0.85 of its field spectrum at 2.5-3.5 (no absorber there -> those modes
  never exchange; the start persists) while hot ends at the own rates (0.57). Not a failure of the rule: a mode coupled to
  nothing keeps its energy. Kirchhoff needs a wall that is "black" over the band.
- 1-2 band empties in all: the store (~0.26 per element) rarely affords the higher quanta (h m w0 = 0.45 m) -> emission almost
  only at m = 1: the cold-wall (h nu >> content) limit of the quantum gate -- the Planck mechanism, here as a rule property.
- Material dependence remains (peak at each wall's own rate): expected while content << quantum; the test is whether raising the
  energy moves the peak up (Wien) and the shape stops depending on the rate spread.
