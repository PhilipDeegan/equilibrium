# 2026-12-13

Goal (Philip: "do a on 4 cores"): a rule in which undoing a local structure costs something, so that bound islands exist
(for Saha, item 3 of 12-12, and maybe as a slower carrier for the wave, item 2). Code in gate/, building on 12/12/gate.

## Barrier (gate/barrier.py): build-and-release, a switch also needs the store >= B (pays only the cost)
B 0 = build-and-release (E 4: walls 1.30, switches 0.487, same). Scan B 1-8 x E 2-6, n 24, random and ordered starts (gate/scan_B*.log):
the barrier blocks wall removal as much as creation, so walls pile up (1.6-2.3 per site, near random) and stay; island length 1
everywhere; at high B start-dependent (ordered stays ordered to E 4-5, random stays glass). No islands: dead end.

## Swap (gate/swap.py): count conserved -- no single switches; unlike hex neighbour pairs exchange states
Each tick one hex direction and one parity class of pairs 2 apart (no two active pairs touch; needed: with all pairs at once the
wall bookkeeping broke and energy was not conserved). Stores topple at 8 as before. Minority fraction q fixed = a density.
- own-store payment (each position pays its own wall change): low E frozen (1e-4 swaps/site/tick); E >= 4 one state (slab dissolves
  to the random start's cluster mix). Cause: a singleton hop costs 0 in total but -7/+7 split, so the +7 side can never pay.
- --carry (the store travels with the state): low E frozen completely. --level (non-swapping pairs level stores by 1): still frozen.
- --pool 1 (the pair pools its stores: each keeps its own result where >= 0, the partner covers the rest): moves at every E.
  n 24, q 0.1, t 16000, fraction of minority as free singles (random / slab start): E 1 0.05 / 0.02 (condensate), 1.5 0.10 / 0.10,
  2 0.15 / 0.19 (8+: 0.68 / 0.66), 2.5 0.22 / 0.26, 3 0.28 / 0.33, 4 0.37 / 0.41, 5 0.42 (slab still dissolving), 6 0.43.
  Smooth rise of the free fraction with energy; both starts agree from E 1.5 (E >= 5 slab slow). Energy and count conserved exactly.

## Saha grid (swap --pool 1, n 32, 32000 ticks, random / slab starts; logs gate/saha_n32_q*_E*.log)
Fraction of the minority that is free (single, no alike hex neighbour), random / slab start (* = starts not yet agreeing):
| q \ E | 1 | 1.5 | 2 | 2.5 | 3 | 4 |
|---|---|---|---|---|---|---|
| 0.02 | 0.57 / 0.15 * | 0.65 / 0.38 * | 0.67 / 0.57 | 0.74 / 0.62 | 0.78 / 0.66 | 0.86 / 0.71 |
| 0.05 | 0.13 / 0.04 * | 0.26 / 0.13 * | 0.37 / 0.25 | 0.47 / 0.38 | 0.53 / 0.45 | 0.61 / 0.50 |
| 0.1 | 0.03 / 0.01 | 0.09 / 0.07 | 0.16 / 0.15 | 0.21 / 0.23 | 0.27 / 0.30 | 0.35 / 0.38 |
| 0.2 | - / 0.007 | 0.025 / 0.029 | 0.056 / 0.064 | 0.07 / 0.10 | 0.08 / 0.11 | 0.12 / 0.13 |
- Saha direction on both axes: free fraction rises with energy and with dilution (lower q). q -> 0 tends to all free: the vacuum as
  Saha with particles infinitely apart (Philip 12-12).
- With a condensate present the free density q x is roughly fixed at fixed E (saturated vapour): E 2: 0.012, 0.016, 0.015, 0.012 for
  q 0.02-0.2. At q 0.2 E 3-4 a box-sized droplet coexists with less vapour than q 0.1's smaller clusters (curvature?), unresolved at n 32.
- Low q and low E: random start stays a supersaturated vapour and the slab stays bound (no agreement by 32000): a nucleation barrier.
- Bound objects exist now because the count is conserved: a cluster cannot vanish, only shed or take single cells.

## Mass action per cluster size (gate/massaction.py; n 40, random start, settle 16000, 160 samples 200 apart; logs gate/ma_n40_*, gate/ma2_n40_*)
Philip: several Saha forms exist; the sharp test for the cluster (multi-stage) form is K_k = c_k / c_1^k (c = clusters per site) fixed in q
at fixed bath. q -> 0 is a finite limit (x -> 1), only q = 0 is empty bookkeeping (0/0).
- At fixed total E, K drifts up with q: K2 7.8 -> 12.1 (E 2, q 0.01 -> 0.05), 6.0 -> 7.3 (E 3), 4.7 -> 5.4 (E 4); K4 x3.8 at E 2.
- Bath control: the minority's walls take energy, so at fixed E the stores (the bath) are lower at higher q (1.92 -> 1.65 at E 2).
  Fit per q, K2 = A exp(B / T) with T = store level per site, 5 energies each: residuals <= 5% (Boltzmann/Saha form holds at each q).
  | q | B (T = stores) | A | B (T = stores + 0.5) | A |
  |---|---|---|---|---|
  | 0.01 | 1.82 | 3.12 | 2.60 | 2.73 |
  | 0.02 | 2.10 | 2.94 | 3.03 | 2.51 |
  | 0.03 | 2.26 | 2.86 | 3.30 | 2.38 |
  | 0.05 | 2.45 | 2.81 | 3.65 | 2.25 |
  Dilute limit (joint fit): A ~3.1, B ~1.8 (stores as T). Counting expectation: a pair removes 2 unlike bonds (binding 2 in wall
  units) and has 8/2 = 4 placements per site; A 3 and B 1.8 are close but the bath scale (stores vs stores + 1/2) is not pinned.
- About 40% of the drift at fixed E is the bath; the rest is real: the effective binding B grows linearly with density
  (dB/dq ~ 14 to 24). Opposite sign to Debye / pressure lowering (where dense neighbours weaken binding). Cause open.

## Discussion (Philip, 12-13)
Saha has many macroscopic quantities that can hide things (my K = A exp(B/T) fit also invented a "T": energy, not temperature).
8 particles at cube corners, periodic, then slowly grow spacing to reach the vacuum (signposts: Born lattice energy / Born-von Karman,
Mott transition of expanded H, Rose-Smith-Ferrante UBER, Luscher exponential vs QED_L power-law finite-volume corrections). Charged
lone particle in a periodic box: "no solution" = torus topology + QED's infinite-reach vacuum (Buchholz: charge not localizable).
Philip: there is no box; overlapping regions (4^3 at stride 2 in a periodic 10^3), inseparable; the global state is just a
consequence of connectedness, subsystems might know each other only through chains; chaining can hold tension -> entanglement
(tension canal); the canal may pre-exist (QFT vacuum entanglement / harvesting as signposts); a vacuum knows its own boundaries =
willing capacitance (Casimir); correlations don't exist per se, they are encoded in the equilibrium state (balloon stretches equally).

## Equilibrium of the medium around a structure (gate/settle.py, swap --pool, n 40, settle 8000, average 32000; logs gate/settle2_*)
Time-averaged store, total energy per site (store + half of each unlike bond) and minority fraction vs distance from the surface of
a minority slab (width 6) or ball (diameter 14); far = d > 12 (slab) / 13 (ball). E 3-6 (gate/settle_*): structures dissolve or the
medium topples everywhere -> not equilibria; E 1.5-2.5 hold.
- Slab (flat): outside, the store dips (E 2: -0.59 at d 0-1, -0.15 at 2-3, ~0 by 12) but the total energy stays ~flat (+0.04 to +0.06
  out to d ~12): the store dip is energy handed to vapour walls. The surface itself carries the wall energy (+0.36 to +0.47).
- Ball (curved, bound object): the total energy outside dips: E 1.5 -0.13 at d 1-2 -> 0 by d 5; E 2 -0.20 (d 1-2), -0.14, -0.07,
  -0.03, -0.02, -0.006 (d 6-7), then a slight excess +0.02 to +0.04 at d 7-12; E 2.5 -0.35 (d 0-1) -> 0 by d 7. Interior also below
  far (-0.2 to -0.7: ordered inside, no walls, low stores). Decay ~x0.5-0.7 per cell (exponential-looking, length ~2 cells) -- finite
  reach, short; box 40 too small to tell a power-law tail.
- Direction (ball, store - far, E 2, d 0-2/2-4/4-6/6-8): [100] -0.41 -0.24 -0.15 -0.08, [110] -0.45 -0.21 -0.15 -0.09, [111] -0.48 -0.33
  -0.18 -0.01: about equal (within ~20%, [111] slightly deeper near).
Reading: a finite bound object sits in a depression of the medium's total energy (a moat) with a slight excess shell beyond; a flat
boundary does not dig one. Conserved energy: the moat's deficit sits in the surface wall and the outer excess shell.

## Two balls (gate/twoballs.py; n 48, E 1.25, radius 6, 60000 ticks, seed 5; logs gate/two_g*.log, gate/two_one.log)
Centre separation, start -> t 60000: gap 2: 14.00 -> 13.53 (-0.47); gap 4: 16.00 -> 15.54 (-0.46); gap 6: 18.00 -> 18.00; gap 8:
20.00 -> 19.81 (-0.19). Single-ball control: centroid wanders <= 0.15. Short gaps approach steadily (2-3x control), wider ones not
(fits a moat reach of ~5-7 cells). Gap 2: a neck joined the two into one cluster at t 20000-25000, then split again.
Caveat: both balls still evaporating (1837 -> ~1550 sites); shared vapour between them shadows the facing sides, which alone moves
the centroids inward (the rule's own medium-mediated interaction, Le Sage-like) -- not yet separable from a lasting attraction.
Next: longer runs after sizes settle, 2 seeds.

## Scale knob (Philip: vary scale like a PDE parameter): ball moat at half (n 20, d 7) and double (n 80, d 28) scale vs n 40, d 14
(gate/scale05_ball_E*.log, gate/scale2_ball_E*.log; times x4 at double scale). Question: does the moat reach scale with the object
(geometric) or stay fixed in cells (rule-level)?
Results (E 2 unless noted; logs gate/scale05_*, scale14_*, scale2_*, settle2_ball_E2_s6). Total-energy deficit outside the ball:
| run | min | back to 0 at d | in R | integrated deficit |
|---|---|---|---|---|
| R 7 s5 / s6 | -0.20 / -0.22 | 7 / 6 | 1.0 / 0.86 | -1318 / -1615 |
| R 10 s5 / s6 | -0.22 / -0.26 | 6 / 7 | 0.6 / 0.7 | -2831 / -3503 |
| R 14 s5 / s6 | -0.26 / -0.25 | 8 / 8 | 0.57 | -7821 / -7574 |
| E 2.5: R 7 / 10 / 14 | -0.35 / -0.35 / -0.38 | 7 / 8 / 10 | 1.0 / 0.8 / 0.71 | -2415 / -5274 / -13238 |
Half-scale (R 3.5) balls dissolve at E 2 and 2.5 (only E 1.5 holds: min -0.22, reach ~5).
NOT EQUILIBRATED: the second half of every averaging window has a deeper and wider moat than the first (R 14 s6: d 5 -0.06 -> -0.10,
d 6 -0.02 -> -0.07, d 7 0.00 -> -0.04; R 7 s6: d 4 -0.03 -> -0.10). The moat is still spreading outward, so the "reach" above is set
by elapsed time, not by the object; the scale comparison is inconclusive. Integrated deficit grows faster than R^2 (x2.2 for R 7->10,
x5.3 for 7->14) but is time-limited too. Seeds agree to ~10-20%.
Next: time series of the moat at fixed R (does its reach saturate = finite reach, or keep spreading ~sqrt(t) until the box?).

## Moat in time (gate/moattime.py; 10000-tick window means of total energy per site minus the exact global mean; logs gate/mt_*.log)
| run | ball sites, start -> t 200k | zero-crossing d at t 10k / 40k / 100k / 200k |
|---|---|---|
| R 7, E 2, n 56 | ~2870 -> 628 | 3 / 6 / 9 / 11 |
| R 7, E 2, n 80 | ~2870 -> 730 | 3 / 7 / 9 / 13 |
| R 10, E 2, n 56 | ~8400 -> 4128 | 3 / 6 / 12 / 13 |
| R 7, E 2.5, n 56 | ~2870 -> 23 | 4 / 7 / 10 / 15 |
- The moat spreads ~sqrt(t) and does not depend on the box (56 vs 80 alike).
- Every ball was dissolving: at E 2 the box's equilibrium vapour (~0.015 per site) exceeds the ball. Each evaporated cell becomes a
  vapour single holding 8 walls of energy taken from nearby stores; the vapour diffuses outward and carries that energy away. The
  "moat" is the wake of evaporation, not an equilibrium shape around a bound object (consistent with the slab: a large reservoir,
  flat total energy). At E 2.5 the depression outlives the ball (slow relaxation).
- So the 12-13 ball profiles and the two-ball approach were measured during evaporation.
Check running: a stable ball (box vapour capacity below the ball): n 40, R 7, E 1.25 and 1.5.
Stable-ball check (n 40, R 7; gate/mt_n40_*): E 1.25: ball 2502 (t 10k) -> 2342 (80k) -> 2229 (160k) -> 2232 (200k): size steady over
the last 40k ticks, and the depression stays: -0.12 -0.13 -0.10 -0.05 -0.06 at d 1-5, ~0 beyond d ~6 (t 160k and 200k windows alike).
E 1.5: still shrinking (1964 -> 1839), not settled. So a stationary ball does keep a moat, shallower than during evaporation
(-0.12 vs -0.3) with reach ~5-6 cells; one energy, one seed, 40k ticks of steady size: provisional.

## Discussion: zeta zeros / primes (Philip: if a discrete system is real it inherits prime relations by default)
Montgomery-Dyson: nuclear resonances are GOE, zeta zeros GUE (11-29: Kelvin cavity Poisson -> GOE with an obstacle -> GUE with
circulation; bare Kelvin graph fails the Ihara/Ramanujan bound). Three default inheritances: (1) periods in a box of n follow the
factorisation of n (CRT; Martin-Odlyzko-Wolfram 1984, rule 90 periods from ord_n 2); (2) a reversible rule is a permutation of states,
and generic permutation cycle statistics = prime-factor statistics of integers (Granville, anatomy of integers and permutations);
(3) zeta functions are products over prime cycles, spectra are tied to them by trace formulas (Ihara, Selberg, Gutzwiller; Berry:
zeros as spectrum of prime orbits of length log p). Proposed test: full cycle structure of a small reversible Kelvin rule on tiny
periodic boxes (cycle-length law vs permutation/prime law; periods vs box factorisation).

## Primes as the continuous <-> discrete crossover (Philip); lattice zeta test (gate/lattzeta.py, gate/lattzeta.log)
Philip: pi describes a relation, irrational = scaleless; finding the primes is how you convert continuous to discrete. Exact
version: Riemann's explicit formula, pi(x) = Li(x) - sum over zeros - ...: smooth density (coarse) + one wave per zero (corrections)
= the prime staircase (discrete); RH = corrections ~ sqrt(x), shrinking as fast as possible.
Test on our lattice: BCC sites in a ball of radius r at a random centre. Poisson summation gives the variance of the count error
exactly from the dual lattice (FCC: integer k, even sum): Var(N - V) = rho^2 sum_{k != 0} (r/|k|)^3 J_{3/2}(2 pi r |k|)^2; large r:
rho^2 r^2 Z*(4) / (2 pi^2) with the Epstein zeta Z*(4) = sum |k|^-4 = 6.3346. No free parameter. 2000 random centres per r:
| r | 2 | 4 | 8 | 16 | 24 | 32 | 48 | 64 |
|---|---|---|---|---|---|---|---|---|
| measured rms | 2.17+-.03 | 4.09+-.07 | 7.76+-.12 | 17.88+-.28 | 30.45+-.48 | 26.02+-.41 | 55.5+-.9 | 84.6+-1.3 |
| exact dual sum | 2.15 | 4.05 | 7.86 | 17.85 | 31.22 | 26.02 | 57.19 | 89.55 |
| asymptotic | 2.27 | 4.53 | 9.06 | 18.13 | 27.19 | 36.26 | 54.38 | 72.51 |
Exact sum matches within 0-2 sigma to r 48, including the non-monotonic dip at r 32 (26 vs smooth 36): the lattice's own zeta sum
knows the arithmetic of each r. r 64: 3.7 sigma below (dual cutoff |k| <= 60 suspected, open). Relative rms error on pi ~ r^-2
(3e-2 at r 2, 4e-5 at r 64) with the coefficient set by Z*(4). The discreteness correction of the lattice's pi is a zeta-function
quantity of the lattice, as the prime corrections are of Riemann's zeta.

## Prime-cycle test (gate/primecycles.py): full cycle structure of a reversible Kelvin rule
Rule: swap without stores -- unlike hex pairs (one direction, one parity class per substep, 64 substeps per tick) exchange only if
the wall count is unchanged; each substep is an involution, so the tick is a bijection; count and energy conserved (asserted).
Box n 4 (128 cells), m minority cells, every configuration enumerated. Random-permutation reference: cycles ~ ln N + 0.577; largest
cycle / N averages 0.624 (Golomb-Dickman = mean log-share of the largest prime factor of a random integer; one sample has sd ~0.19).
- Bare lattice: m 2, E 16: 7616 configs, 1832 cycles (ref 9.5), largest 0.023; m 3, E 22: 57344, 11056 cycles, largest 0.038; E 24:
  280448, 15792 cycles, largest 0.006. Cycles in identical families (symmetry copies) + near-free hopping: regular, not prime-like
  (cf. 11-29: bare Kelvin too regular).
- With frozen cells (context that breaks the symmetry; still bijective), m 3, seed 3, largest cycle / N in the two big sectors:
  2 frozen: 0.35 (E 22), 0.69 (E 24); 6 frozen: 0.61, 0.74; 16 frozen: 0.61, 0.58 -> near 0.624. But cycle counts stay far above
  ln N (thousands of fixed points / small cycles: trapped configurations), and the second-largest cycle is ~0.04 (random ref ~0.21):
  one giant chaotic cycle plus a regular, trapped remainder. One seed per setting; needs seeds for a distribution.
Reading: symmetry-broken context turns the regular cycle structure into one with a prime-law giant cycle (like obstacle -> GOE in
the 11-29 cavity); the bare lattice does not inherit the prime statistics by itself, the context does.
Not done yet: periods vs box factorisation (linear rule), seeds.
Seeds (gate/prime_seeds_f6.log; n 4, m 3, 6 frozen cells, 10 layouts): mean share of the 1st / 2nd / 3rd largest cycle:
E 24 (N 280448): 0.491 / 0.197 / 0.095; E 22 (N 57344): 0.467 / 0.133 / 0.072. Random permutation: 0.624 / 0.209 / 0.088.
E 24's 2nd and 3rd match the permutation law; the 1st is low by ~0.13, about the share held by trapped states (fixed points
~1000 + small cycles). E 22 has more trapped states (fixed points 5000-7500 of 57344). Per-layout scatter of the 1st (0.23-0.74)
matches a random permutation's (sd ~0.19).
Box factorisation (gate/boxperiods.py, gate/boxperiods.log): linear reversible Kelvin rule (s_next = XOR of 8 hex neighbours XOR
s_prev), one-cell seed, return time vs box n:
- n = 2^k: period 2^(k+1) (4, 8, 16, 32, 64 for n 2-32): tiny.
- odd prime n: period 2 (2^k - 1) with k = ord_n(2), or 2 ord_n(2) when that order is odd: n 3 -> 6, 5 -> 30, 7 -> 126 (ord 3 -> k 6),
  11 -> 2046, 13 -> 8190, 17 -> 510, 31 -> 2046 (ord 5 -> k 10); n 19, 23, 29 beyond 1e5 (predicted 2 (2^18 - 1) = 524286 etc.).
- n = 2^j m: period = 2^j x period(m) (6 -> 12, 10 -> 60, 12 -> 24, 14 -> 252, 20 -> 120, 26 -> 16380, 28 -> 504, 30 -> 1020).
Periods are fixed entirely by the box's prime factorisation through the multiplicative order of 2 (Martin-Odlyzko-Wolfram 1984
structure, here on the Kelvin lattice): the counting sense of "inheriting primes" holds exactly.
Equilibrium moat, more runs (n 40, R 7, 300k ticks): E 1.25 seed 6: ball 2094 (250k) -> 2108 (300k), steady; depression -0.05 to
-0.14 at d 1-6, ~0 by d 7-8. E 1.0 seed 5: ball still shrinking slowly (2421 -> 2372 over the last 100k), depression -0.03 to -0.09
out to d ~8-10. With E 1.25 seed 5: a stationary ball keeps a moat of ~-0.1 with reach ~6-8 cells (2 seeds agree).
Two stable balls (n 48, E 1.0, R 6, 300k ticks; gate/two_E1_g*.log; first launch failed, relaunched 16:13):
- gap 2: fused by t 20000 into one cluster (3493 sites) centred at the midpoint (x 23.7 of 24) and stayed one object to t 300000
  (3200 sites). Bound pair -> merged object (at E 1.25 the gap-2 neck formed and broke again).
- gap 4: separation 16.00 -> 15.61 (40k) -> 15.71-15.81 (80-160k) -> 15.46 (240k) -> 15.40 (300k): net -0.6, still approaching while
  sizes are nearly steady (1597 -> 1593 over the last 40k). Control (single ball, E 1.25) wandered <= 0.15. Slow attraction within
  the moat reach (gap 4 < 6-8). No control at E 1.0 and one seed: provisional.

## Eight corners vs single ball (gate/eightballs.py; E 1.0, R 7, 150k ticks, seed 5)
8 balls on the corners of a cube of side a in a periodic box 2a (a 24/32/40/48; surface gaps 10/18/26/34; cube centre 14-35 cells
from each surface). gate/eight_a*_E1.log.
- All 8 survive at every spacing; no pairing, fusion or collapse. Nearest-neighbour separation drops ~0.2-0.3 at EVERY spacing
  (24 -> 23.80, 48 -> 47.77): distance-independent, so not an interaction -- a systematic of centroids of unevenly evaporating
  balls. The 12-13 gap-4 "approach" (-0.6 / 300k) is the same rate: withdrawn as evidence of attraction (gap-2 fusion stands).
- Vacuum is inert: at a 40/48 the centre region (r <= 3) is frozen, store exactly 0.826 / 0.896 from t 10k to 150k. Stores move only
  via minority swaps or topple at 8, so a region without minority has no events: energy is carried only by particles (vacuum =
  puddle, particles = batteries). At a 24 vapour has reached the centre and it fluctuates +-0.2.
- Saha catch: vapour grows with vacuum volume (a 24: ~800, level by 60k; a 48: 2148 and rising). Particles survive expansion only
  while the vacuum is small or cold.
Single-ball control (--single: one ball, box a, same readouts + centroid shift): first queue hung (pgrep waiter matched itself);
relaunched 18:2x.
Single-ball result (gate/single_a*_E1.log): per-ball size and vapour equal the 8-ball run's per-ball values at every spacing
(a 48: 2625 vs 2622 sites, vapour 266 vs 268; a 40: 2646 vs 2647; a 32: 2679 vs 2700; a 24: 2778 vs 2790): with relative freedom the
8 corners act as 8 independent copies; the single periodic ball is an exact stand-in here. Single centroids wander 0.1-0.5 per axis
with no partner; nearest-neighbour separation is a minimum over neighbours, so it falls under pure wander -> the -0.2-0.3 drop
(and the gap-4 -0.6) need no force. Centre at a 48 frozen (store 0.919 for 150k). a 24 centroid has a wrap bug (absolute -1.65).
Conclusion: nothing propagates through empty medium in the swap rule; partners are felt only via vapour exchange. To see chaining /
tension between particles the medium needs a carrier (e.g. 12-12 refractory wave) or charged objects.

## Phase mixing / echo with the 12-07 receivers (echo/phasemix.py; Landau-damping signpost)
IDEALISED receivers (12-07 pair-hop stand-ins, own frequency 0.515/sqrt(m), coupled only by current to the reversible lattice
photon), periodic 36^3, no damping anywhere; all kicked v 0.1 at t 0. Coherence = rms of the mean current / rms per receiver.
- Same m (control, 27): coherence 1.000 throughout; kinetic share beats 0.42-0.57 with the box field (period ~120).
- m spread 2-6 (27, spacing 12): coherence 0.87 -> 0.27 (t 50) -> 0.05 (t 330) while per-receiver rms stays 0.070 -> 0.065 and the
  receivers keep their energy (kinetic share 0.49 -> 0.42-0.45): the collective signal vanishes, the energy does not (Landau-like,
  collisionless, nothing imposed). Partial revival 0.16 at t ~600 (finite set of cycles -> recurrence).
- Dense (216, spacing 6): same, coherence -> 0.02. No locking through the shared field at this coupling.
- Coherence falls BELOW the random-phase floor (1/sqrt K: 0.19 for 27, 0.07 for 216): the mean current is actively cancelled,
  probably by the box's uniform (k 0) field mode acting back on the collective current. Not checked.
- Two kicks (t 0, 200): no echo at 400 (0.088 vs 0.070 single-kick), as required for this exactly linear system; the bumps at
  ~600 are in the single-kick run too (recurrence). An echo needs amplitude-dependent cycles: the real structure's job.
Variants (echo/pm_*.log; coherence / receiver energy share):
- Random hop axis + sign (mixed) and a 54^3 box: same as aligned in 36^3 (0.04-0.05 at t 300) -> the below-random dip is NOT the
  uniform field mode or the box. Likely cause: m chosen evenly spaced (linspace) -> evenly spaced frequencies cancel like a
  Dirichlet kernel (~1/(K dw t)) until recurrence; a random draw of m should sit at the 1/sqrt K floor (semi-stochastic context).
- Narrow spread (m 3.5-4.5, 4x narrower): coherence 0.49 at t 100 vs 0.11 -> dephasing time ~ 1/spread.
- q 0.3: slower dephasing (own frequency comes from the self-field, so q sets the time scale). q 3: receivers hand most energy to the
  field (share 0.49 -> 0.11-0.25), coherence stays 0.1-0.25: field-dominated, still no locking (dense 216 too).
Semi-stochastic context (echo/pm_rand_s1-8.log: random sites, random hop axis/sign, m drawn uniformly 2-6, 8 seeds): coherence after
t 200 fluctuates 0.04-0.40 around the random-phase floor (rms over windows/seeds printed in the session: ~0.19 = 1/sqrt 27); revivals
at seed-dependent times. Confirms the earlier below-floor dip (0.05) was produced by the evenly spaced frequencies (idealised context),
not by the dynamics. Energy stays in receivers (0.41-0.49) in all seeds.
Semi-stochastic reruns (gate/eight_a24_jit_s6-8.log, gate/two_E1_g2_s6.log): 8 corners at a 24 with centres jittered +-2 and radii
6-8 (sizes 1876-3985), seeds 6-8, 150k ticks: all 8 survive in every seed; mean nearest-neighbour change +0.10, -0.14, +0.02 (min
+0.13, -0.04, +0.15): mixed signs, no approach -> independence holds without the symmetric cube. Each ball loses ~70-120 sites
whatever its size (no ripening of large at the expense of small within 150k). Gap 2 seed 6: fused by t 10000 into one body at the
midpoint (x 24.0), stays one to 150k -> fusion at contact confirmed (2 seeds).

# Handover summary (moved from agent.md, 2026-12-16)

## A-10. 2026-12-13 (details: exp/2026/12/13/status.md, code exp/2026/12/13/gate/, imports 12/12/gate)
Rule with bound objects: swap.py --pool 1 = count-conserving swap (unlike hex pairs, one direction + one parity class of pairs 2
apart per tick, so no two active pairs touch) paying the wall change from the pair's pooled stores; stores topple at 8. Energy and
count exact. (Rejected: barrier.py switch threshold -> glass; own-store payment / --carry / --level -> frozen at low E.)
- Saha direction: free fraction rises with E and with dilution (q). Mass action K_k = c_k/c_1^k (massaction.py) drifts with q;
  Philip: Saha hides things in macroscopic quantities (my exp(B/T) fit invented a T). Event ledger (local bind/unbind causes) not done.
- Medium around structures (settle.py, moattime.py): flat slab -> total energy flat (store dip = energy in vapour walls). Balls in big
  boxes evaporate and leave a sqrt(t)-spreading wake (not equilibrium). Stationary ball (n 40, R 7, E 1.25, 2 seeds): moat ~-0.1,
  reach ~6-8 cells. Scale knob (R 3.5/7/10/14) inconclusive (runs not equilibrated).
- Two balls (twoballs.py, n 48, R 6, E 1.0): gap 2 fuse into one object and stay; gap 4 -0.6 over 300k is centroid wander, not
  attraction (see 8 corners).
- 8 corners (eightballs.py, a 24-48, E 1.0, and --single control): per-ball size/vapour identical in both -> independent; vacuum
  without minority is inert (no events, stores frozen): only particles carry energy; nothing propagates through empty medium.
  Rerun with jittered centres / drawn radii (3 seeds): still independent; gap-2 fusion confirmed (2 seeds).
- Phase mixing (echo/phasemix.py, 12-07 IDEALISED receivers on the lattice photon): collective current dephases while receivers keep
  their energy (Landau-like); time ~1/spread; no locking even dense/strong; linear -> no echo (needs amplitude-dependent cycles).
  Below-floor coherence was an artefact of evenly spaced frequencies: random context (8 seeds) sits at 1/sqrt K exactly.
- Method (Philip 12-13, semi-stochastic): deterministic rule, randomised context, several seeds; tidy setups leave fingerprints.
  Velocity is derived (memory): Landau = rate matching of cycles, sign = lag/lead count.
- Discussion (memory updated): 8 particles at cube corners, grow spacing to the vacuum (signposts Born lattice energy, Mott, UBER,
  Luscher exp vs QED_L power law); no box -- overlapping regions, global state = connectedness, chains may hold tension (canal),
  vacuum knows its boundaries = willing capacitance; correlations are encoded in the equilibrium state (balloon), not things.
- Primes (Philip: a real discrete system inherits prime relations; primes = the continuous <-> discrete crossover; pi = relation,
  irrational = scaleless; no i needed: i = quarter cycle). lattzeta.py: random-centre ball-count error on the BCC lattice = exact
  dual-lattice (Epstein zeta) sum, 0-2 sigma to r 48 (r 32 dip reproduced), rel. error 0.135/r^2 -> 1e-44 at r 3.7e21 cells.
  primecycles.py (reversible swap without stores, n 4, full enumeration): bare lattice regular; with frozen cells the cycle shares
  approach the random-permutation / prime-factor law (2nd/3rd largest 0.197/0.095 vs 0.209/0.088; 1st 0.49 vs 0.624, deficit =
  trapped states). boxperiods.py: linear reversible Kelvin rule periods set by box factorisation (2^k -> 2^(k+1); odd p -> 2(2^ord-1)).
NEXT: give the medium a carrier (12-12 refractory wave or charged objects) so partners can be felt through empty space; then redo
8 corners vs single (poke response / echo vs box size and factorisation, Philip 12-13). Open: event ledger; mass-action drift cause; r 64 lattzeta 3.7 sigma; 12-12 item 4 (A-8 leftovers).
