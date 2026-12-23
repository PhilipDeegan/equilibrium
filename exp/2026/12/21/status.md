# 2026-12-21

## Exact pair books, rest cost, recombination (pairs2.py; diag.py, diag2.py; runs/)
Continues 12-20 (b) (exp/2026/12/20/pairs.py). Same wave train (lam 32, sig 64, free peak 19538, cubic 2048x2x2, periodic),
ceiling 2N = f x peak, Qd 1e7, light out at 1200 steps vs free.

- Invariant of the coupled step at fixed pair count n: H = W(p,C) + sum (2Qd/n) J^2 - 2 p J (12-20 books lacked the cross
  term -2pJ and accounted creation mid-kick with p^2 only -> 5 % error). Creation now at the step boundary, J solved from
  H(after) + rest = H(before): creation exact to 1e-15 (diag2.py splits bulk / create / recombine).
- Remaining bulk drift (1.3e-2 with recombination) = current granularity: J in whole counts, few pairs per link -> one current
  unit carries 2Qd/n. Fix: current in units 1/S. S 100: drift 5e-6 (S 1: 1.3e-2), books 1.00000-1.00009 to 9600 steps.
  Same lesson as 12-20: counts must be deep enough, here in the carrier's current.
- Recombination rule (tau): links no longer above the ceiling lose ceil(n/tau) pairs per step; their current share + rest go back
  to push along the current (J truncated toward zero; push residue carried). Rest cost r = rf x 4 x 2N per pair.

light out right (left ~ same), S 100:

| f | tau 0 | tau 200 | tau 20 | rf .5 tau 0 | rf .5 tau 20 |
|---|---|---|---|---|---|
| 1.2 | 0.64 | 0.92 | 1.00 | 0.64 | 1.00 |
| 0.8 | 0.37 | 0.51 | 1.00 | 0.35 | 1.00 |
| 0.4 | 0.11 | 0.13 | blows up ~900 | 0.11 | 0.70 |

- No recombination: energy parks in the pair current (0.33 / 0.57 / 0.74 at f 1.2/0.8/0.4) and stays; with rest cost .22-.23 of
  the energy sits as rest. f 0.4 now stable to 9600 steps -> the 12-20 blowup at 2400 was the books error, not physics.
- Fast recombination: pairs are a transient detour, light comes out whole (1.003 / 0.997); slow recombination keeps part.
- Instability = pair pile-up: on a few links the current re-drives push over the ceiling each cycle, n grows until n ~ Qd
  (f 0.2 Qd 1e7: n 9.6e6 at blowup; f 0.4 tau 20: 8.6e6 -> 1.2e7 at blowup). Bound from the step: plasma rate 2n/Qd plus
  field rate must stay below the update (positivity of H: n/(2Qd) + 3/4 < 1 worst mode). Qd 1e8 / 1e9 stable at f 0.2
  (light 0.03 / 0.02, all into current). So pair density needs its own ceiling n <~ Qd/2 -> where does the excess go? (same
  destination question one level down).

## Pair density ceiling (pairs3.py; runs/cap_*.log)
nmax = cap x Qd per link. heat: a full link makes no new pairs, the excess field energy goes into its existing pairs' current
(same exact solve, m limited). spill: full links pass excess pairs to x neighbours (half each way), target current solved so
the books hold. Light out at 2400+ steps is NOT usable (periodic wrap); read books / current / nmax.
- Cases that never pile up (f 0.4 tau 0, f 0.8 tau 20): nmax 3e4 / 1e4, cap never touched, identical to pairs2.
- Pile-up cases (f 0.2 tau 0; f 0.4 tau 20; both blew up in pairs2):
  heat: stable for cap 0.5 / 0.1 / 0.01, n held at the cap, books 1.00000-1.00008 (tau 20 lost 1e-3, accounted); f 0.2:
  current holds 0.85 of the energy, light out 0.025 at 1200 (pairs absorb it and get hotter instead of denser).
  spill (as built): blows up at cap 0.5 / 0.1 (f 0.2) and even 0.01 (f 0.2, 1200 steps): the interior of a full region cannot
  pass pairs (neighbours full) and creation is not limited there -> n passes the cap. Stable at f 0.4 tau 20 cap 0.1 / 0.01.
  A working spill needs transport through full regions (or creation limited too) -> not done.
- Reading: the density ceiling with the excess going into the existing pairs' motion is enough to remove the pile-up
  instability, exactly booked. Open: is pair speed J/n bounded (it now grows instead of n); spill/transport version.
- Pair speed in heat mode (f 0.2, cap 0.1 / 0.01): max |J/n| 0.051 -> 0.055 / 0.053 over 2400 steps, median ~0.035 -> the
  pairs do not run away in speed either; energy goes into the current spread over the held pairs.

## Spill with transport (pairs3.py spill rewritten; runs/spill2_*.log)
Links above the ceiling pass half their excess to each x neighbour every step, full or not (excess diffuses outward through
full regions); creation unlimited; energy booked exactly (source keeps pair velocity, target current solved).
- No rest cost, f 0.2 Qd 1e7: stable to 2400 at caps 0.1 / 0.01 / 0.001, books 1e-5..2e-4, but pair COUNT keeps growing at
  0.1 / 0.01 (1.2e8 -> 1.6e9; 3.6e7 -> 6.4e7 -> 1.0e8) and n sits above the cap (diffusion lags creation); cap 0.1 blows up by
  4800 (n 7e6 at 2400). Cap 0.001: 8e6 pairs, flat, n 1.3-1.4e4 (1.4x cap). Reason: pairs are free (rest 0), so moving
  them out frees room for more -> unbounded count.
- f 0.4 tau 20: stable all caps, books 1e-4 (lost 1e-3 accounted).
- Rest cost rf 0.5 (pairs3 create previously ignored r -- fixed): everything stable to 4800, pair count bounded (1.5e7 / 2.2e7
  / 8.3e6 for caps .1 / .01 / .001), rest holds .18-.49 of the energy, current .42-.74; at cap 0.1 n peaks 2.2e5 << cap, i.e.
  the rest cost alone stops the pile-up (no cap needed); spill = heat there (no moves).
- Reading: pile-up needs pairs to be free. A rest cost per pair is enough to bound density; with it the density ceiling and
  spill are secondary. Spill spreads pairs ~x 413-2014 (light wraps the box by then; extent not clean).

## Pairs on Kelvin (kpairs.py; runs/kp_f*.log)
Kelvin coupled pair (C first, then push) + pair current: J updated with C from the old push, push gets -2J/w.
Invariant H = |C|^2 + sum w p^2 - p.D^T C/2 + 2Jp + (2Qd/n)J^2 (float check with fixed plasma: drift 2.2e-16 / 2000 steps,
current share 0.28). Same creation rule (per-link ceiling, exact J solve, rest r = rf 4 2N w per pair), S 100, Qd 1e7.
Wave train along x, lam 32, sig 64, 1600 steps. Free per-link peaks: pol y: square-y 19922, hex 9906 (2:1); pol yz (45 deg
in the transverse plane): hex and square all ~14050. Same field amplitude and ceiling (f x 19922) for both polarisations.

| f | rf | pol y: light / current / rest | pol yz: light / current / rest |
|---|---|---|---|
| 1.2 | 0 | 0.63 / 0.34 / - | 0.99 / 0.01 / - |
| 0.8 | 0 | 0.38 / 0.56 / - | 0.65 / 0.33 / - |
| 0.4 | 0 | 0.08 / 0.74 / - | 0.17 / 0.75 / - |
| 0.2 | 0 | 0.019 / 0.58 / - | 0.050 / 0.81 / - |
| 0.8 | 0.5 | 0.36 / 0.35 / 0.23 | 0.63 / 0.20 / 0.16 |
| 0.4 | 0.5 | 0.10 / 0.53 / 0.28 | 0.16 / 0.48 / 0.30 |

- Survives geometry: books 1e-5 (lost <= 6e-6), light out falls with the ceiling like the cubic (f .8: .38 vs cubic .37;
  f .4: .08 vs .11), rest cost holds .12-.30. f 0.2 Qd 1e7 did not blow up within 1600 steps here (not run long).
- Orientation artefact (expected): with a per-link ceiling the threshold field depends on polarisation. Pol y loads the
  square link 2x the hex links -> only square links make pairs; pol yz spreads load (max projection 1.41 instead of 2) ->
  hex and square share, threshold 41 % higher field, f 1.2 almost transparent (0.99 vs 0.63). Same 41 % holds on the cubic
  lattice (axis vs 45 deg). So a per-LINK ceiling is a stencil artefact; an observable-level rule needs the ceiling on a
  site-level quantity (local field magnitude / energy density), which is isotropic by construction.

## Site-level ceiling (siteceil.py; runs/site_*.log)
Ceiling on the local field magnitude instead of each link. Cubic: |p_site| = sqrt(px^2+py^2+pz^2) over a cell's forward links.
Kelvin: sqrt(sum over the 14 links touching the site of w p^2 / 32) (isotropic: sum w l l^T = 16 I); each link scaled by the
smaller factor of its two end sites (forward-only ownership gave a 12 % left/right asymmetry -> symmetrised). Excess scaled
off all links proportionally (direction kept), pairs + current by the same exact solve. Ceiling = f x free peak of the
lattice's own measure. 1200 steps, Qd 1e7, S 100. Light out right (left within 0.02):

| f | cubic link y / yz | cubic site y / yz | Kelvin link y / yz | Kelvin site y / yz |
|---|---|---|---|---|
| 1.2 | 0.649 / 0.945 | 0.649 / 0.644 | 0.625 / 0.989 | 0.697 / 0.698 |
| 0.8 | 0.371 / 0.591 | 0.371 / 0.361 | 0.381 / 0.645 | 0.346 / 0.348 |
| 0.4 | 0.114 / 0.200 | 0.114 / 0.105 | 0.082 / 0.169 | 0.102 / 0.099 |

- Site ceiling removes the polarisation dependence on both lattices (<= 1-3 % vs 40-60 % per link), and cubic vs Kelvin agree
  to ~5-10 % in light out. Books 1e-5 throughout.
- Still stencil-dependent: the PAIR COUNT (sum of link tokens removed) -- cubic pol yz makes 1.5x the pairs of pol y for the
  same light out; Kelvin splits hex/square by orientation. With a rest cost per link pair (rf 0.5, f 0.8) the rest share
  then differs by polarisation (cubic .22 / .34, Kelvin .53 / .39) and light out by 4-7 %. -> pairs must be counted from the
  site magnitude excess too (pair count and rest per site, current distributed over the links), not per link token.

## Pairs counted per site (sitepairs.py; runs/sp_k_*.log)
Site ceiling as siteceil.py; pairs at SITES: m = floor(site energy released / e0), e0 = 4L, link release split half to each
end site; rest rf x e0 per pair (shared back to the links in proportion to their release); a link's plasma uses the mean pair
count of its two end sites; released energy minus rest returned to the affected links' current (exact solve, books 1e-5).
Scaled push rounded to even with a carried residue (truncation toward zero biased the count by the loaded links' sum w|p|:
Kelvin pol y / yz 14 : 11.3 = 1.24, seen 1.23 -> carry cut the gap to 1.09).
- Cubic (f 0.8 rf 0.5, 200 steps): pol y and yz identical: pairs 7.723e6 both, light 0.288 both, rest 0.596 both.
- Kelvin (f 0.8, 400 steps), pol y vs yz:

| lam | rf 0 light | rf 0 pairs y/yz | rf .5 light | rf .5 pairs y/yz | rf .5 rest |
|---|---|---|---|---|---|
| 16 | 0.32 / 0.34 | 1.43 | 0.33 / 0.35 | 1.13 | .29 / .25 |
| 32 | 0.34 / 0.35 | 1.30 | 0.35 / 0.34 | 1.09 | .23 / .21 |
| 64 | 0.13 / 0.12 | 1.28 | 0.13 / 0.11 | 1.10 | .28 / .25 |

  Light out within 2-15 %, but the Kelvin pair COUNT stays 10-30 % polarisation-dependent and does not shrink with wavelength
  (so not a resolution effect); transverse box 1 vs 2: identical per site (not the wrap). Global energies of the free wave are
  isotropic to 1e-5 and the plasma response / current energy are isotropic analytically (sum l l^T = 8 I, sum w l l^T = 16 I),
  so the source is in the creation bookkeeping (release attributed half to each end site; link n = mean of end sites; or
  the repeated re-exceeding driven by the plasma). Open.

## Kelvin pair-count anisotropy pinned (kdiag.py, kslab.py, kopt.py)
- One creation pass on the same free state: pol y / yz identical (pairs 4.3696e5 / 4.3711e5). No plasma (Qd 1e12): identical
  pair counts to 200 steps (4.724e6 both). Gap appears only with plasma acting (Qd 1e9 late, 1e7 from step ~20).
- Linear plasma is isotropic: fixed pair profiles (uniform, slab, smooth slab; link n mean-of-ends or own; weighted or not)
  transmit identically for y and yz (ratio 1.000), exact float books.
- Weighting the plasma by link weight (J += n w p / Qd; invariant re-derived, 9e-16) made the gap WORSE (1.6-2.0) -> not it.
- Cause: the CURRENT CREATED at a pair event. Each link's current is solved from that link's own released energy (sqrt of
  energy -> nonlinear in the push pattern), so the link currents do not form a field pattern. Non-field (optical) share of J
  right after the first creation: pol y 0.30, pol yz 0.64 (both stay there without plasma). With plasma this current drives
  non-field push (2e-3 -> 2.4e-2 y, 1.3e-2 yz), which re-exceeds the ceiling differently -> pair count diverges.
  Cubic has no non-field link patterns (3 links = 3 components) -> isotropic.
- Fix (not built): the pair current as a site vector V (3 components), link currents its projection J_i = n (V.l_i)-type,
  coupled through the site field reconstruction; energy solve per site for one scalar -> current is a field pattern by
  construction.

## Site-vector pair current (sitevec.py; runs/sv32_*.log)
Pairs AND their current at sites: V = 3-vector per site; links feel l.(V_a + V_b) (push -= that), V += n F / Qd with
F = sum over the 14 touching links of w l p; invariant term (Qd/n)|V|^2 + V.F (float, fixed pairs: drift 3e-16; wrong
cross sign drifts 3.5e-2). Creation: site ceiling as before, m = max(1, floor(E/e0)) per site, new current along the removed
field direction, ONE scalar per site solved exactly (current is a field pattern by construction). Site plasma is ~32x stiffer
per pair (Qd 1e7 blew up everywhere) -> Qd 3.2e8 to match the per-link plasma. 400 steps, pol y vs yz:

| case | light y / yz | pairs y / yz | rest y / yz | lost |
|---|---|---|---|---|
| lam 32 f .8 rf 0 | 0.311 / 0.311 | 2.484e6 / 2.484e6 | - | 1e-5 |
| lam 32 f .8 rf .5 | 0.325 / 0.323 | 2.619e6 / 2.626e6 | .140 / .141 | 1e-5 |
| lam 16 f .8 rf .5 | 0.344 / 0.344 | 6.865e6 / 6.864e6 | .181 / .181 | 2e-6 |
| lam 64 f .8 rf 0 | 0.119 / 0.085 | 2.03e6 / 1.94e6 | - | 2e-3 / 7e-5 |
| lam 64 f .8 rf .5 | 0.089 / 0.081 | 2.28e6 / 2.22e6 | .146 / .143 | 2e-5 |
| lam 32 f 1.2 rf 0 / .5 | 0.671 / 0.680, 0.671 / 0.671 | 8.24e5 / 8.49e5, 9.07e5 both | .073 both | 1e-5 |
| lam 32 f .4 rf 0 | 0.141 / 0.146 | 6.33e7 / 5.86e7 | - | 1-2e-2 |
| lam 32 f .4 rf .5 | 0.127 / 0.146 | 1.20e7 / 1.27e7 | .321 / .339 | 4e-3 / 1e-2 |
| lam 16 f .8 rf 0 | blows up both (pile-up without rest cost) | | | |

- Pair-count gap 10-43 % (per-link current) -> 0-8 %; most cases identical to 3-4 digits. Remaining gaps sit where "lost"
  is large (1e-3..2e-2: energy the site solve could not place -- disc < 0 or current rounding at dense pairs), i.e. a
  bookkeeping limit, not the lattice.
- Confirms the diagnosis: the anisotropy came from the created current not being a field pattern.

## Dense-pair energy placement (sitevec.py fallback; runs/sv32b_*.log)
All "lost" was disc < 0 (target below the minimum along the removed-field direction; rounding only 2e-6). Fallback: solve
along the line to the site's minimum-energy current V* = -F/(2Qd/n). f .4: lost 1.4e-2 -> 2e-6 / 2e-5 (2 of 380 sites
impossible). Rerun, 400 steps (1200 marked):
- lost <= 1e-4 everywhere, books 1.0000x.
- With rest cost, pol y / yz: lam 16: 6.865e6 / 6.864e6 pairs, light .344 both; lam 32: 2.619 / 2.626e6, .325 / .323;
  f 1.2: identical; f .4: 1.09 / 1.19e7 at 400, 1.94 / 1.87e7 at 1200 (4 %), light .186 / .178; lam 64 pairs 2.28 / 2.22e6.
- Without rest cost (free pairs): f .4 pairs 5.1 / 7.1e7 (light .154 / .144); lam 16 pol yz blows up (pile-up), pol y not
  -> pair COUNT is ill-defined when pairs are free; with a rest cost it is isotropic to ~0-5 %.
- lam 64 light out (.118 / .085) is a measurement artefact: packet sigma 128 > the 20-cell offset of the "out" regions.

Philip (end of session): compensation is expected in a coarse model; where the substrate is computationally irreducible a
coarse rule can only approximate without the correct number of discrete states. -> site ceiling, rest cost, minimum-energy
fallback, remainder carry, finer current units are compensations, not defects; judge them by exact books, survival across
approximations, and shrinking with state count.

## Resolution / depth convergence (converge.py, runs/conv/)
Site-vector pair rule (Kelvin), r = resolution factor: lam 16r, sigma 32r, box 1280r, steps 1200r, Qd x4 per doubling (plasma
rate fixed per wavelength), push depth fixed (peak ~1.8e4). Light out measured beyond +-212r (no wrap). Python r = 1..16
done (r 12 / 24 / 32 Python too); f .8 settles: light .879 .884 .859 .840 .847 .841 .8415 (r 1,2,3,4,6,8,16), rest .049 ->
.0280 (converged by r 8), pairs/length 2.54 -> 1.44e5. f .4 still drifting at r 16 (light .256 .260 .266 r 4,8,16; rest .135
.133 .124) at every depth -> discretisation, not counts.
Depth (push amplitude x0.1 / x1 / x10): books drift ~ 5e3 r / K^2 (r^1.0 at fixed K, K^-2 at fixed r) = 300 x cells per
wavelength / K^2; at K 1.8e3 count error overtakes discretisation from r 8 (light .819, spurious mid field .027).

## C++ pair step (continuous lattice, repo working tree, NOT committed)
inc/eq/core/data/lattice/continuous/adaptive_lattice.hpp: ClusterAnchors::Pair + AdaptiveLattice::set_pair / step_pair /
pair_energy / pair_kinetic (PairGeo tables: 7 forward links = faces 7 6 5 4 9 11 13, 12 triangle legs from kelvinpair.LEGS);
src/eq/lattice.cpp bindings set_pair, set_pair_state, pair_array, pair_stats, step_pair. Five threaded passes per step
(C + V, p, site magnitude, scaled links, site solve). Originals saved here as *.orig. Build: mkn build -dKOqp mod_lattice -x
mpi -g 0 -W 9 -t 8. Driver cpppair.py (CppPair; box P = (2nx, 2T, 2T), d1 = sqrt3 -> integer positions).
- Bit-exact vs sitevec.py: p, C, V, ns all identical to 1200 steps incl. creation (f .8 / .4 / 1.2, rf .5, pol y / yz);
  rf 0 f .4 blows up in both (pile-up), diverging only after overflow. Small box 17-25x faster; cconverge.py reproduces the
  Python sweep values exactly (r 1 / 2 / 8).
- C++ sweep (cpp_A/B.log, pol y, ampf 1): f .8 light .8423 .8415 .8413 .8425 .8370 .8438 (r 12 16 24 32 48 64) -> .842 +-.003.
  f .4 .2571 .2718 .2636 .2758 .2535 .2391; from r 48 count failure: lost 1.4e-3 / 2.2e-3, middle .014 / .017, r 64 max
  pairs/site 2.1e6 (20x elsewhere) -> fixed depth runs out of counts (books ~ r/K^2), needs deeper push.
- Launch-phase sweep (phase.log, shift in cells): exact period 1 cell, 1/4 <-> 3/4 mirror L/R, books identical. Phase spread
  f .4 .022 .014 .012 (r 4 8 16, ~r^-0.4), f .8 .010 .012 .007. Phase averages f .8 .8449 .8427 .8412, f .4 .2580 .2561 .2660.
  The scatter vs r is launch phase (context the coarse rule does not carry), not noise.
- Not the whole-pair quantum: Mq 16 / 256 (pair quantum split, set_pair Mq) leaves the phase spread unchanged (r 4 identical).
  Not the reference: free run moves 1e-5 with shift. Remaining suspect: the sharp site clip.
- Soft ceiling (set_pair band b): out/ceil = x below 1-b, (1-b) + b tanh((x-1+b)/b) above (C1, saturates at ceil); b 0 still
  bit-exact vs Python. Running: band .1 / .3 phase sweep; f .4 r 32 48 64 at ampf 10.
- Deep push (ampf 10, K 1.8e5) f .4: light .2675 .2647 .2720 (r 32 48 64), books 4-6e-6, middle .003 .010 .001 -> the r 48/64
  ampf 1 drop (.2535 .2391) was count failure. f .4 sits at .267 +-.004, inside the phase spread (~.012 at r 16).
- Soft band WORSE (band0.1/0.3.log): light f .8 b .1 .813 .790 .724 (r 4 8 16, still falling), b .3 .59 .56 .54; phase spread
  not reduced (b .1 r 16 f .8 .724-.762); field stuck in the middle .03-.12; lost up to 5.6e-3. Confounded: knee at (1-b) ceil
  lowers the effective cap, and every lightly clipped site still makes >= 1 whole pair. Not a test of sharpness yet.
- Rounded knee (cap unchanged, C1 quadratic corner over +-b/2, Mq 256; knee0.1/0.3.log) ALSO worse: f .8 light .834 .795 .795
  (b .1, r 4 8 16) and .745 .740 .708 (b .3) vs hard .840 .841 .842; rest .036 / .053 vs .028; middle field up to .07 / .12;
  phase spread not reduced (b .1 r 16 f .4 .213-.253 vs hard .259-.270). Any clipping below the cap traps field in the middle
  (sub-cap sites trimmed every step). Smoothing the clip is not the compensation; the hard clip is the best behaved rule so far.
  Phase dependence (+-.006 at r 16) stays unexplained; candidates left: even-rounding of the scaled push, Rs carry start.
- Phase spread split (shifts 0 .25 .5 both directions; seed*.log = Rs carry seeded pseudo-random, phase_deep = ampf 10):
  r 4: identical in all (f .8 .010, f .4 .022; deep identical to 4 digits) -> pure lattice geometry at low r.
  deep push (finer rounding): spread f .8 .010 .012 .0027, f .4 .022 .0044 .0107 (r 4 8 16) vs ampf 1 .010 .012 .0067 /
  .022 .014 .0124 -> at r >= 8 part of the spread is count granularity.
  seeded carry (ampf 1): spread up to .03, mean down (f .8 r 16 .833-.836 vs .841), middle field up to .046 -> the carry
  state is a hidden degree of freedom whose weight grows with r at fixed depth (same as books ~ r/K^2); zero carry start is
  the favourable special case. Two parts: geometric (falls with r) + count (grows with r/K^2, removed by depth).
  Coarse observable = deep push + phase average: f .8 .8405 +-.0014, f .4 .265 +-.005 at r 16.

## Deep phase sweep r 32 (runs/conv/phase_deep32.log, ampf 10, shifts 0/.25/.5, right / left light out)
| r | f .8 mean | range | f .4 mean | range |
|---|---|---|---|---|
| 4 | .845 | .010 | .253 / .260 | .006 / .022 |
| 8 | .845 / .841 | .008 | .258 / .260 | .003 |
| 16 | .840 / .841 | .0024 | .264 / .266 | .005 / .011 |
| 32 | .841 / .844 | .0044 / .0033 | .270 | .0047 |
The phase spread stops falling: ~.003-.005 at r 16-32 for both f. Deep push does not remove it at r 32.
f .4 mean still drifts up with r (.253 -> .270), above the r 32-64 ampf 10 figure .267.
Books 1.000003-4, lost <= 4e-6.

## Integer clip (C++ set_pair iD > 0; runs/conv/iclip_*.log)
Site clip in integers: ceiling rounded to an integer, compare m2 with 32 ceil^2 (no sqrt), scale = k/D with
k = isqrt(32 ceil^2 D^2 / m2), links 2*carry(p k, 2D) with an integer residue. Rest of the rule unchanged.
iD = 0 still bit-exact vs sitevec.py (1200 steps).
- r 4, D 2^24: equals the float clip to 4 digits; D 1024 shifts up to .008; D 16 up to .015 (coarse scale = worse).
- r 16/32, D 2^24 vs float (shifts 0/.25/.5):
  f .8: identical to 4 digits except r 32 shift .5 (.8413 vs .8423). Robust.
  f .4: r 16 .2641/.2721/.2605 vs .2656/.2653/.2603; r 32 .2733/.2700/.2586 vs .2675/.2712/.2722.
  A ~1e-7 change in the clip's residue moves f .4 by up to .014, more than the phase spread (.005).
  So at f .4 the phase spread is sensitivity to the rounding state, not a geometric part; the sqrt is not its source.
  Pooled r 32 f .4 (6 runs): .269 +- .005; f .8 .842 +- .002.

## kappa residue carried (set_pair kc; runs/conv/kc*.log)
The site solve rounds V to 1/S and dropped the energy miss into lost; kc carries it into the site's next solve target.
kc off still bit-exact vs sitevec.py. The miss was ~1e-7 of the total.
r 32 f .4 (shifts 0/.25/.5): float .2675/.2712/.2722, float+kc .2704/.2704/.2720, int .2733/.2700/.2586,
int+kc .2626/.2695/.2724. Float and integer clips still disagree with kc (up to .008): the residue is not the source.
f .4 moves by up to ~.01 under ANY sub-unit change to the rule's rounding (clip residue, kappa residue).
f .8 stays within .001 except single cases.
Pooled over 4 rounding variants x 3 phases x 2 ends:
  r 16: f .8 .8405 +- .0013, f .4 .2646 +- .0036; r 32: f .8 .8422 +- .0022, f .4 .2692 +- .0043.
Reading: at f .4 the outcome depends on the rounding context below one count; the coarse observable is the pooled
mean (spread ~.004), as with the launch phase. f .4 mean still rises r 16 -> 32 (.265 -> .269).

## Counter-propagating pulses, polarisation (pol.py, runs/pol/r4.log)
Two launches at x0 -+ 1200 (r 4), free until the halves separate (1200 steps), outer halves zeroed, then the clip
(ceil = f x single travelling peak 89459) for 4800 steps. f > 1: single pulses never clip (singles 1.0000), so all
loss is from the meeting. Interaction loss (1 - pair out / free pair out):
| f | y:y | y:-y | y:yz (45) | y:z (crossed) |
|---|---|---|---|---|
| 1.1 | .672 | .580 | .534 | .345 |
| 1.3 | .481 | .443 | .423 | .082 |
| 1.5 | .347 | .300 | .178 | 0 |
| 1.7 | .156 | .158 | .050 | 0 |
| 1.9 | .019 | .022 | 0 | 0 |
Cut-offs follow the peak of |a + b| over the overlap: crossed sqrt 2 (1.41), 45 deg sqrt(2 + sqrt 2) = 1.85, parallel 2.
Books 1 +- 3e-6.
Reading: the clip sees only the site magnitude of p, so (1) parallel > crossed, the reverse of the EH order
(crossed : parallel = 7 : 4); (2) a threshold, not a smooth amplitude^4 onset; (3) a single pulse self-clips
(light out .84 at f .8), while EH has no single-wave self-interaction. All three point at the clip's argument:
a quantity that vanishes for one travelling pulse (p sector vs C sector balance, plus their alignment) is the EH analogue.

## Invariant clip (set_pair wF, wG; inv.py, pol.py --w; runs/pol/inv*_r4.log)
Site vectors from the rule's own state: P = sum_i W_i LV_i (p_j,i + p_jb,i), B = sum_t NT_t C_j,t with NT the 12
triangle normals halved (all |n|^2 = 8 -> small-integer vectors). Single travelling pulse: sum|P|^2 / sum|B_unit|^2 =
16.059 (r 2), 16.015 (r 4): -> 16 as 1/r^2, i.e. exactly 8 with the integer normals. Balance F = (P^2 - 8 B^2)/2,
alignment G^2 = 8 (P.B)^2. Single pulse: G = 0 exactly, max|F| .067 (r 2) .034 (r 4) of the meeting scale (-> 0 as 1/r).
Parallel meeting: F ~ 1, G = 0. Crossed meeting: G ~ 1, F .05/.024. The two EH invariants appear unasked.
Clip: site clips when wF F^2 + wG G^2 > ceil^4; p scaled by s, s^2 the largest root of the quadratic in s^2.
Ceil = f x peak over the free y:y meeting. Interaction loss at r 4:
| f | 1:1 y:y | y:-y | y:yz | y:z | 4:7 y:y | y:-y | y:yz | y:z |
|---|---|---|---|---|---|---|---|---|
| .3 | .896 | .907 | .899 | .888 | .904 | .927 | .892 | .905 |
| .5 | .810 | .780 | .680 | .621 | .804 | .799 | .710 | .731 |
| .7 | .427 | .429 | .341 | .349 | .395 | .405 | .418 | .485 |
| .9 | .031 | .049 | .044 | .065 | .032 | .048 | .110 | .191 |
| 1.1 | | | | | 0 | 0 | 0 | .017 |
Single pulses pass untouched from f .3 (single peak .130 of the meeting at r 4, .185 at r 2: -> 0 as 1/sqrt r);
at f .1 they self-clip (light out .19). Books 1 +- 3e-6. Bit-exact vs sitevec.py with wF = wG = 0.
4:7 puts crossed above parallel near the cut-off (cut-offs 1 vs (7/4)^(1/4) = 1.149): the EH order, but the
weights are inputs here. Derived: the F/G split, beta = 8, single-pulse transparency as r grows.
Still a threshold, not the EH weak-field amplitude^4 onset.

## Invariant clip r 8 (runs/pol/inv47_r8.log, 4:7)
Single peak / meeting peak: .185 (r 2), .130 (r 4), .092 (r 8) = 1/sqrt r -> 0. Singles now pass untouched even at f .1.
Meeting peaks y:z 1.150, y:yz 1.083 (r 4: 1.149, 1.082). Interaction loss r 8 (r 4):
| f | y:y | y:-y | y:yz | y:z |
|---|---|---|---|---|
| .3 | .914 (.904) | .926 (.927) | .895 (.892) | .899 (.905) |
| .5 | .812 (.804) | .783 (.799) | .703 (.710) | .706 (.731) |
| .7 | .370 (.395) | .393 (.405) | .412 (.418) | .479 (.485) |
| .9 | .042 (.032) | .048 (.048) | .106 (.110) | .192 (.191) |
| 1.1 | 0 | 0 | 0 | .015 (.017) |
Converged in r to ~.02. Books 1 +- 6e-6.

## Handover summary (moved from agent.md, 2026-12-21)
   12-21 (exp/2026/12/21/status.md, pairs2.py): exact books (H needs cross term -2pJ; current in units 1/S, S 100 -> 1e-5);
   recombination fast -> light out whole, slow -> partial, none -> parks in current; rest cost works; instability = pair
   pile-up to n ~ Qd (plasma rate vs update) -> pair density needs its own ceiling (destination one level down).
   Density ceiling (pairs3.py): full links put the excess into their pairs' current ("heat") -> pile-up gone, books 1e-5;
   neighbour spill as built still blows up (full interiors can't pass pairs). Spill with diffusion through full regions:
   stable but free pairs grow without bound; a REST COST per pair alone bounds density (no cap needed) -> pile-up needs free pairs.
   Kelvin pairs (kpairs.py): exact invariant (2e-16), same light-out vs ceiling, books 1e-5 -> survives geometry. Per-LINK
   ceiling is 41 % polarisation-dependent (cubic and Kelvin alike) -> ceiling must sit on a site-level magnitude.
   Site ceiling (siteceil.py, field magnitude per site, symmetric over touching links): polarisation gap gone on both
   lattices (<= 3 %), cubic vs Kelvin light out within ~10 %. Pair COUNT / rest per link token still anisotropic.
   Per-site pairs (sitepairs.py): cubic exactly isotropic; Kelvin light out within ~2-15 % but pair count 10-30 %
   polarisation-dependent. PINNED: per-link energy-solved current at creation is not a field pattern (non-field share
   0.30 y / 0.64 yz), plasma then drives Kelvin's optical link patterns; linear plasma itself isotropic (kslab.py).
   Site-vector current (sitevec.py, exact invariant): Kelvin pair-count gap 10-43 % -> 0-8 % (most cases identical);
   residue where the site solve cannot place energy (lost 1e-3..2e-2 at dense pairs); needs Qd x32 (stiffer per pair).
   Dense-pair placement fixed (fallback to the site's minimum-energy current): lost <= 1e-4; with rest cost pair count
   isotropic to 0-5 %; without rest cost the count is ill-defined (pile-up).
   Convergence (converge.py / cconverge.py, runs/conv/): light out f .8 -> .842 +-.003 (r 8..64), f .4 -> .267 +-.004
   (r 32..64, needs push depth K 1.8e5; shallow K fails from r 48: books ~ r/K^2). C++ pair step DONE (continuous
   AdaptiveLattice::set_pair/step_pair, bindings in lattice.cpp, NOT committed, originals exp/2026/12/21/*.orig; bit-exact
   vs sitevec.py; cpppair.py driver). Scatter = launch phase (exact 1-cell period): geometric part (r 4 fixed, falls with r)
   + count part (carry state / rounding, grows r/K^2, removed by depth). Not the pair quantum (Mq), smoothed clip WORSE
   (band tanh / rounded knee trap field mid-box) -> hard site clip kept. Coarse observable = deep push + phase average.
   Deep phase sweep r 32 (phase_deep32.log): spread does NOT keep falling, floor ~.003-.005 at r 16-32 (f .8 and .4);
   f .4 mean still drifts up (.253 r4 -> .270 r32). C++ pair step committed (e5ff4c5, a032a4e).
   Integer clip (set_pair iD, no sqrt, k/D scale, integer residue): D 2^24 = float clip; f .8 robust, f .4 moves up to .014
   on a ~1e-7 residue change -> f .4 spread is rounding-state sensitivity (pool runs: r 32 .269 +- .005).
   kappa residue carried (set_pair kc): not the source either; any sub-count rounding change moves f .4 by ~.01. Pooled
   (4 rounding variants x 3 phases) r 32: f .8 .842 +- .002, f .4 .269 +- .004 (still rising from r 16 .265).
   Counter-propagating polarisation (pol.py, runs/pol/r4.log): loss set by peak |a+b| only (cut-offs crossed 1.41, 45 deg
   1.85, parallel 2) -> parallel > crossed, REVERSE of EH 7:4; threshold not amplitude^4; single pulse self-clips (EH: none).
   Clip argument = site magnitude of p alone. Candidate (discuss): clip on a quantity vanishing for one travelling pulse
   (p vs C sector balance + alignment), weights as small integers (4, 7?).
   DONE (set_pair wF, wG): site P (links) and B (triangles, integer normals) give F = (P^2 - 8B^2)/2, G^2 = 8(P.B)^2;
   beta = 8 exactly in the limit; single pulse G = 0, F -> 0 as 1/r (transparent from f .3 at r 4); parallel drives F,
   crossed drives G. 4:7 weights give the EH order (inputs, not derived). Still a threshold. Open: where would 4:7 come
   from (the carrier's structure, as spin does in QED); weak-field onset.
   r 8 confirms: single peak .092 of the meeting (1/sqrt r -> 0), meeting losses converged to ~.02 vs r 4.
   NEXT (discuss): graded onset (amplitude^4); 4:7 from the pair carrier's coupling to F vs G. Then rule constants as small-integer ratios ('t Hooft: integers in the RULE, not the counts).
   NEXT: polarization / counter-propagating ratios for (T-U)^2 vs (E.B)^2 analogue (EH constants); couple the field layer to
   the cell layer (content footprint as local stiffness -> refraction from structure); carried-exchange canal (discuss).

## Handover summary (moved from agent.md, 2026-12-23)
0. Field layer, coupled-pair rule (12-20..21; exp/2026/12/21/status.md). Rule: exp/2026/12/21/sitevec.py (site ceiling, pairs
   with rest cost, site-vector current, exact books ~1e-5). C++ pair step: continuous AdaptiveLattice::set_pair/step_pair
   (bindings src/eq/lattice.cpp), bit-exact vs sitevec.py; options Mq (pair quantum), band (soft knee, worse), seed,
   iD (integer clip), kc (carried site-solve residue), wF/wG (invariant clip). Drivers: cpppair.py, cconverge.py (single
   pulse light out vs r), pol.py (counter-propagating pulses by polarisation, --w), inv.py (site P/B diagnostics).
   Where it stands:
   - Magnitude clip (site |p|): light out f .8 .842 +- .002, f .4 .269 +- .004 (r 32, pooled over launch phase and
     rounding variants; f .4 is rounding-state sensitive and still rising with r). A single pulse self-clips (EH: none), and
     meetings rank parallel > crossed (reverse of EH 7:4): the clip argument was wrong.
   - Invariant clip: site P (links) and B (triangles, integer normals) give F = (P^2 - 8B^2)/2, G^2 = 8(P.B)^2 (beta = 8
     exactly in the limit). Single pulse G = 0, peak -> 0 as 1/sqrt r (transparent); parallel drives F, crossed G; 4:7
     weights give the EH order (inputs, not derived); losses converged r 4 -> 8 to ~.02. Onset is still a threshold.
   NEXT (discuss): graded onset (amplitude^4); 4:7 from the pair carrier (V couples to P only, cannot tell F from G);
   rule constants as small-integer ratios ('t Hooft: integers in the RULE, not the counts); couple the field layer to the
   cell layer (content footprint as local stiffness -> refraction from structure); carried-exchange canal.
   Earlier on this line: 12-19 mover3d / pressure cycle, 12-20 crossing packets (ehlat.py: (T-U)^2 term = EH form), tokens,
   Saha limit, finite-capacity carriers, counts/rounding floors (see those days' status.md).