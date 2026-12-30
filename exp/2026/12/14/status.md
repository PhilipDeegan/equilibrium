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

## 3d exact ledger + Wien sweep (jeans/thermal4.py, ledger_check.py, w_r{1,2}_e*.log)
- The scheme conserves a modified energy exactly: 0.5(E^2+B^2) - dt/2 B.CE + sum 0.5(v^2+w^2x^2) - dt/2 w^2 x v - dt/2 qc E_el.v
  (fit over 27 sign combinations: spread 1e-15). Drain/fire now credit/debit that form -> drift 1e-16 over t 4000.
- Wien sweep (hot walls, cap 10, total 20k/60k/180k): NO shift. Store stays ~3.3-3.7k (r1) / 5.3-6.3k (r2) at every energy: ~one
  quantum per element; the extra energy sits in the cycles. The cavity line stays at each wall's lowest rate (r2: 0.5-0.75 bin
  0.64 / 0.86 / 0.83 as energy rises x9). Mean omega meaningless (r1 dominated by uncoupled 2.5-3.5 band).
- Cause (by construction): the store fires as soon as it affords ONE quantum, so it never holds enough for m >= 2; with
  proportional drain from every cycle and refill into m = 1 the rule is a funnel to the lowest line at any energy.
  -> Requirement: firing must not be triggered by the lowest quantum. Candidate (Philip's "re-emission at a slightly later
  point"): fire on the element's own clock (every N own cycles), emitting what the store affords then -> store content at firing
  scales with the intake rate (temperature) -> higher packets affordable when hotter (Wien by rule, not imposed).

## 3e clock-triggered firing (jeans/thermal5.py, c_r{1,2}_e{20000,180000}_N{5,40}.log): every N own cycles an element fires ONE
packet, the largest affordable h m w0 (m <= 4). Ledger exact (1e-16).
- Energy now moves the emission UP (Wien-like, from the rule): cavity peak at 20k -> 180k:
  r1 (lines 0.3-2.4): 0.5-1.25 -> 2.0-2.5 (0.72);  r2 (lines 0.5-3.6): 0.5-1.0 -> 3.0-3.5 (0.73, N 40) / 2.5-3.0 (0.56, N 5).
  But at 180k it saturates at the TOP harmonic (m = 4 always affordable): a ladder of wall lines, not a Planck shape; peak still
  set by the wall's lines -> universality still fails (lines are material-specific; field modes off the lines don't exchange).
- Field share rises with energy: r2 N40 630/20k (3 %) -> 20.9k/180k (12 %): field ~ wall^1.66 (Stefan-Boltzmann would be ^4 if
  wall energy ~ T; not comparable yet).
- Delay N acts as a temperature scale: longer delay -> more accumulated per firing -> higher packets.
- ARTEFACT: the 0-0.25 bin carries 25-59 % at 20k: static (non-propagating) E building up -- the current coupling E -= qc v moves
  charge between bond ends, the walls polarise/charge. Needs a charge-neutral coupling (or accept as wall polarisation, but it
  grows).
- "Largest affordable" is an imposed choice -> saturation; Planck needs the choice among affordable m to come from something
  (counting, context), not "always biggest".

## Fine ensemble wall, stage 1: uptake only (jeans/ensemble.py, e_*.log). Box 32^3 + sponge, Gaussian beam (width 5) at omega onto
a 1-cell layer of 3200 electrons (own rates 0.3-0.6, lines 1-4x, width 0.08), 9 cells from the source. Field energy offered at a
bond: gamma E^2 x (mean willingness in its footprint), willingness = headroom x resonance; when a footprint (radius fp x lambda)
pools one quantum h omega it goes to the most willing electron weighted by exp(-r^2/2(R/2)^2) from the offers' centroid. No
release yet. t 800.
- Absorbed/injected: omega 0.6 0.026, 1.0 0.139, 1.6 0.103 (resonance-set); fill 0.5 at 1.0: 0.078 = 0.56 x empty (mean
  headroom ~0.55) -> coarse law candidate: uptake = A(omega) x mean headroom. Footprint size 0.1/0.25/0.5 lambda: 0.140/0.139/
  0.139 -- by construction (intake uses the footprint mean), selection only decides WHO, not HOW MUCH.
- Winners sit at the footprint centre: 99-100 % within 0.4 R (uniform disk: 16 %); at fp 0.1 more spread.
- Content among resonant beam-core electrons (0..10+ quanta), omega 1, t 800:
  fp 0.1: 89 52 45 38 25 31 15 5 9 6 6   (smooth decay, closest to geometric)
  fp 0.25: 150 29 24 27 18 20 13 11 7 7 15
  fp 0.5: 219 21 24 13 11 9 2 6 3 1 12  (winner-take-most: a few centre electrons keep winning until headroom drops)
  -> the centre preference concentrates uptake; larger footprint = stronger concentration. Not a steady state (no release).
Next: release by the same selection (most loaded near the centre of an emission footprint), steady-state histogram, then fit the
coarse law (uptake/release vs omega, mean headroom) and check Kirchhoff on it.

## Clock toy (clock/clock.py): Philip's rule -- a quantum takes the cheapest path: a neighbour (12, first two triangular shells)
costs 1/(cap - n_j), holding costs 1/(cap - n_i + 1), ejecting into the box costs box_cost (x (1 + local box occupancy) when
--leak); edge = cold body at edge cost. Integer quanta, cap 20, one move per site per tick, random order (semi-stochastic). R 20
(1459 sites), 60k ticks, stats over the second half.
- Fixed box cost: an all-or-nothing SWITCH. box 0.1: 100 % emitted, all from the centre (hold cost reaches 0.1 at n 11);
  box >= 0.25: 0 % emitted, all conducted. Drive rate x8 changes nothing (fill profile identical): the cheapest-path rule moves
  quanta down any gradient of >= 2 for free, so the body's state is set by thresholds, not by the power going through.
- Local box occupancy (an emission raises that spot's box cost, leaking 0.05/tick = field carried away): the body HEATS with
  power and the emitting area SPREADS: drive 0.81 -> 12.5 quanta/tick: centre fill 11.3 -> 16.1 (~ +1 per doubling: power ~
  exp(fill)), emission share at r < 4: 1.00 -> 0.30, the rest from r 4-12. Hot body = larger glowing area + hotter core.
- Content histogram = the radial ramp of the gradient (linear fall), no geometric tail in any run: deterministic downhill transfer
  makes gradients, not a Boltzmann spread. The tail needs something else (uptake by a spread of receivers, own clocks, context).

## Metal toy (clock/metal.py): three tiers on the 12-neighbour sheet (517 sites): shared free-electron pool (one participant, cap
10/site) <-> bound electrons (quanta 3-8 units, random; cap 4 q; exchange with the pool once per g ticks, random phase) -> lattice
(quantum 1, cap 20) -> neighbours; emission: bound lines (whole quantum) or lattice IR (1 unit), each costing box x (1 + local
occupancy). Same cost form for all: cap/(cap - n) (fill-based), cheapest path, integer, random order.
- Uniform body: lattice fill flat with radius (5.10/5.17/5.08/5.08), IR per site flat -> one glowing structure, no hot spot.
- Steady fills equalise across tiers (pool 0.25 / bound 0.26 / lattice 0.26 at drive 20): equal marginal cost.
- Coupling sets absorption: g 512 (weak): pool saturates, only 5.6 of 80 per tick taken (7 %), the rest refused (= reflected):
  weak free->bound coupling = poor absorber = poor emitter (polished metal reading), from the rule.
- Line vs IR share with power (g 1): drive 5/20/80: lines 0.62/0.55/0.73 -- not monotone; inconclusive.
- Pulse into the pool: two-temperature relaxation: pool first, bound and lattice after, time ~ 1/coupling (g 32: ~30 ticks, g 512:
  ~600). THEN FROZEN: fills 0.05/0.10/0.11 stay forever, zero emission -- below the emission threshold (hold 1/(1-0.1) = 1.11 <
  box 1.2) a body keeps its energy: cold bodies don't radiate at all. Unphysical: threshold rule has no tail. Pool residue 0.05 <
  bound 0.10: whole-quantum discreteness stops exchange.
- Histograms narrow (lattice 5 +- 1): deterministic cheapest path evens out. Both the frozen cold body and the missing tail say
  the same: the rule needs fluctuation from context (who/when), not only cost comparison.

## Glow toy (clock/glow.py): lattice sheet (517 sites, 12 nbrs, cap 40) + box packets of size s = 1..16 (a size = a frequency
channel). A site ejects the excess above the box price: the size s maximising sum_{j<=s} [hold_j - b0 (1 + local packets of size
s)] (b0 1.1 per unit); else passes 1 unit to the cheapest neighbour. Packets hop to a random neighbour each tick (field travels;
the randomness is the context), and are absorbed where the receiving cost is below the local price (same rule reversed). Closed
sheet (edges reflect), energy conserved, start uniform.
- Wien-like shift from the rule: init 5/10/20 per site -> mean packet size 1.32 / 2.91 / 4.83; energy-weighted peak s 1 / 1 / 9.
- Field share rises steeply with energy: box/total 0 (init 2), 0.16, 0.50, 0.69.
- Lattice content now has a TAIL (init 20, by 2 units: 0.51 0.31 0.09 0.05 0.02 0.009 0.003, roughly geometric) -- fluctuation
  from arriving packets (context), not from noise terms. Init 10: 0.86 0.11 0.02 0.006.
- Box occupancy per size (init 10): 0.88 0.27 0.15 0.096 0.068 0.050 0.040 0.034 ... vs Bose-Einstein 1/(e^{s/T}-1) fit at
  s 1-2 (T 1.38): 0.88 0.31 0.13 0.058 ... 0.013 at s 6 -> head matches, tail ~ s^-1.3, much HEAVIER than exponential: not Planck.
  Init 20 runs into the size cap 16 (truncated).
- Cold: init 2 (fill 0.05) stays frozen, zero field: hard onset at hold cost = b0, fill 1 - 1/b0 = 0.09 for ANY capacity -> a
  material-independent glow onset (Draper-point-like) -- but a hard zero below it, real bodies only become invisible.

# Handover summary (moved from agent.md, 2026-12-16)

## A-11. 2026-12-14 (details: exp/2026/12/14/status.md; code eps/split.py, casimir/casimir.py; imports 12/07/receiver/bloch.py)
- Discussion (memory): Ry = 1/2 alpha^2 mc^2 (v1 = alpha c, closure 1/n^2); units human, c real as a relation; no "local observer";
  relative c(x) legitimate across contexts (GR index, full factor 2); c is a product, eps0 circular -> break into parts.
- split.py: lattice photon c^2 = (sum loop A A^T) / (sum bond l l^T) per cell = 3/2 exactly (12 planar + 12 skew loops: 2 + 1, bonds
  2), times 1/(bond capacity x loop inertia); weighted loop classes match to 4 digits. Capacity and inertia remain inputs ->
  Philip: find them by survivor tests (integer counts, charge-count offload step, saturation).
- casimir.py (WallBoundary(like=conductor|magnetic), slab spectrum, unit floor per mode): conductor|conductor -pi^2 c/720 x 1.006,
  magnetic|magnetic 1.003, conductor|magnetic repulsive 0.875 (Boyer 7/8). What plays hbar open (base-band floor candidate).
- lifshitz.py (constant eps/mu walls) and profile.py (charge profiles: bound/free populations, imaginary-frequency sum): glass, plasma
  and Drude metals within 1-3 % of continuum Lifshitz (same estimator: d^5 x 2nd diff reads +7 % at d 6); glass|iron repels. Large
  gaps were domain-limited (in-plane periodic images; and the wall is a layer on a mirror -> use layered reference). Iron (mu 100,
  omega_p 1) failed: skin depth 0.12 cells; resolvable iron (1.3 cells) matches -> electron-set lengths below the cell need resolving
  or a derived surface rule (Philip: iron = electrons). Real iron's mu shows only in the thermal zero-frequency term.
JeansCube (code exp/2026/12/14/jeans/: modes.py, cube.py, thermal{,2,3,4,5}.py, ensemble.py, ledger_check.py):
- Stage 1 (modes.py): cavity mode count finite (top sqrt(24)), low omega = V w^3/(3 pi^2 c^3), surface excess ~ wall area; van Hove
  excess then cutoff 3.97; 4 gapped bands per cell (reservoir issue for equipartition).
- Stage 2 (cube.py, conductor walls + hole + ring detector): closed = leak-tight (detector exactly 0); leak h2/h4/h8 lifetimes
  54k/3.8k/1.0k (x14 then x3.6 ~ area); small hole = long-wavelength filter (h2: x1000 from omega 0.25 to 1, local omega^3.6-5,
  Bethe omega^4); low band dipole-like angular fall; linear walls never redistribute (control).
- Stage 3 walls as participants (Philip: cycling structure, accept, re-emit later at lower frequency; intake may be "sphered" or
  "toroided" not ^2 -> p parameter): 3a one-way -> everything piles at own rates (IR); 3b capacity + harmonics -> broadband intake
  but line emission = absorptivity != emissivity -> spectrum follows the wall (Kirchhoff fails by construction); requirement: take in
  where you give out. 3c intake only through own cycles: cold/hot starts CONVERGE when lines cover the band (zeroth-law pass); modes
  coupled to nothing keep their energy. 3d exact ledger: the scheme conserves 0.5(E^2+B^2) - dt/2 B.CE + sum 0.5(v^2+w^2x^2) -
  dt/2 w^2xv - dt/2 qc E.v (1e-16). Store firing at first affordable quantum = funnel to lowest line at any energy (no Wien). 3e
  clock-triggered firing (every N own cycles, largest affordable): Wien-like upward shift but saturates at top harmonic, static E
  build-up artefact (current coupling moves charge), not Planck.
- Discussion: Planck = discrete steps + how often content affords them (Boltzmann counting, no probability); Mpemba / heating vs
  cooling asymmetry (Lapolla-Godec, Ibanez 2024: heating faster) -> measure relaxation vs start; hot bodies open own channels
  (convection/wind: excess builds its way out) -> release must depend on content, not fixed leak.
- ensemble.py (Philip: a photon engages a spread of electrons, taken by the most willing in its footprint, centre preferred; then a
  coarser wall with modified uptake rules): uptake = A(omega) x mean headroom (fill 0.5 -> 0.56x); centre preference concentrates
  (bigger footprint = winner-take-most). No release yet.
Clock/metal/glow toys (code exp/2026/12/14/clock/, numba, integer quanta, 12-neighbour triangular sheet = Philip's "clock"):
- clock.py (Philip: emission is the counterbalance when ejecting is cheaper than passing to filling neighbours): fixed box cost =
  all-or-nothing switch, power-independent; local box occupancy -> body heats with power (~+1 fill per doubling), glowing area
  spreads. Histogram = gradient ramp, no tail.
- metal.py (Philip: iron = nucleons + shared free electrons passing to bound ones, one structure): uniform glow, equal fill across
  tiers, two-temperature pulse relaxation ~1/coupling, weak coupling -> pool saturates, absorbs 7 % (poor absorber/emitter).
  Defect: cold body frozen (zero emission below threshold), narrow histograms.
- glow.py (Philip: iron's spectrum changes with temperature; Draper point, recalescence as signposts): size-variable packets
  (excess above the box price), packets travel at random and are reabsorbed (closed): Wien-like shift (mean size 1.3/2.9/4.8 at
  5/10/20 per site), field share 0.16/0.50/0.69, lattice gets a roughly geometric tail from arriving packets (context). Occupancy
  matches Bose-Einstein at s 1-2, tail ~s^-1.3 (too heavy, not Planck); hard onset at fill 1 - 1/b0 for any capacity (Draper-like
  but dark below).
NEXT (resume): glow.py price rule that makes big packets rarer (per-unit cost counted at post-ejection fill / needs all s units held
at once) -> aim at exponential tail; then lift S cap; metal.py + glow merge (free pool, bound lines, lattice continuum); recalescence
(paths rewired at a fill threshold); cold glow (below-onset dimness); then the coarse wall law -> JeansCube Kirchhoff test. Also
parked: thermal Casimir, integer leapfrog survivor test, far-field detector + threshold receivers (Born click test via ensemble
uptake), caustic knots (Qian/Karimi PRL 137 233802, 2026) as structure-by-context test.
