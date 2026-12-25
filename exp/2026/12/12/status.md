# 2026-12-12

## Gate rule (gate/; TODO 0 of agent.md A-8)
Philip 12-12 ("ok" to: smaller cell = sink, absorbing enlarges the cell): so the stored count IS the cell size s (no new variable),
integer, floor 1 (never empty). Kelvin BCC, 14 neighbours, synchronous. A site whose drop to its lowest neighbour reaches T passes J
counts to that one neighbour (least resistance; ties by a rotor pointer). Counts conserved exactly. gate.py, pile.py, drive.py.
- Single pile (pile.py): stores and comes to rest; cone falling ~1 per cell (slope = threshold), extent [100] 5 / [110] 4.2 /
  [111] 4.3 for N 2000 (round within lattice granularity). Radius grows as N^(1/4) (height ~ radius).
- Driven (+1 at the centre every 2 steps, ground = sites beyond r 6 held at the floor, absorbs; n 20):
  T 2 J 1: loads (first output after 3116 stored), then a single steady channel: exactly 1 out every 2 steps, period 2, no
  bursts (~3.5 sites moving = one path to ground). A conduit, like a wire. Larger quanta (T 4 J 2, T 8 J 4) only make the output
  come in lumps of J, still periodic: no build-and-release.
  Reason: receiving raises the receiver (negative feedback), so the slope sits at threshold and trickles.
- Hysteresis (start a jump at drop >= T, keep going while >= Toff < T; one bit per site "conducting", like breakdown vs
  sustaining voltage): BUILD AND RELEASE appears. T 4 / off 2 (t 20k-40k): storage swings 8265-9485 (std 252); output in bursts
  of 3 to 833 counts, roughly flat per decade from 10 to 300 (heavy tail, box-limited), quiet gaps up to 594 steps; the largest
  bursts drain 400-730 of storage then it reloads; up to 20 counts reach ground in one step (several channels at once).
  T 8 / off 2-3 not yet at steady state by 40k (still loading), bursts up to 721.
Reading: least-resistance + threshold alone gives a steady conduit; build-before-jump needs the path to get easier once it starts
carrying (hysteresis = a channel that stays open while in use). Signposts: spark breakdown voltage > arc sustaining voltage, relaxation
oscillators (neon lamp), magnetotail substorms; the burst sizes resemble sandpile avalanches (not tuned).
Size check (hysteresis T 4 / off 2, +1 every 2, second half of each run; gate/size_R8.log, size_R10.log):
  ground r 6 / 8 / 10: storage 8948 / 26252 / 57522 (~R^4); bursts max 833 / 1120 / 1502, 90 % quantile 137 / 278 / 370; counts
  per decade-third (3-10 .. 1000-3000) R 6 [109 29 26 25 6 0], R 8 [192 59 57 71 36 3], R 10 [197 85 49 65 59 6]: roughly flat
  between 10 and 300 at every size and the tail extends with the system (no built-in size; cutoff set by the box / ground radius).
  Caveat: R 10 still loading slowly (storage 58.0k -> 59.1k in the second half).
Two sources 8 apart, own storage tracked, ground beyond 6 of both (gate/exchange.py, exchange_sep8.log, n 24, 150k steps): independent.
  corr of storage changes 0.00, lagged corr |.| < 0.03 up to 1000 steps, a big A drop is followed by a big B drop within 50 steps
  only 8 % of the time. Each discharges to its own nearest ground; the partner is not a preferred receiver while ground is nearer.
Philip 12-12: no 'history'/'memory', only the total state; the iron dropped in water was already in the total state, only its area of direct effect changed. So drive.py's +1 source and absorbing ground (creation / deletion) are open-boundary stand-ins; a closed test relocates counts (a high reservoir region feeding a low region, count conserved, nothing created or deleted).
Philip 12-12: reassess Saha for automata: without a vacuum switching pattern we model absolute zero; and it's the pattern of switches: vacuum as an equilibrium, possibly a base on-off-on-off pattern. Candidate: Kelvin's two sublattices alternating (ev on even ticks, od on odd), structures = modulations / phase defects of it.
Philip 12-12: 'the most willing to switch' -- who switches is decided by willingness (from the state), not an imposed alternation or a rotor order. Reading: the on-off base pattern should EMERGE: a site that just switched is the least willing, so its neighbours become the most willing -> alternation. Replace the rotor tie-break and any imposed sublattice clock with willingness.
Philip 12-12: willingness to switch = capacitance. So one quantity: cell size s = stored count = spare capacity = willingness. Base on-off could be counts swapping: a site that takes becomes fuller (less willing), the one that gave becomes emptier (most willing) -> swap back: on-off emerges from capacity alone (vacuum = a uniform back-and-forth exchange, the floor's own switching).
Philip 12-12: if a certain pattern is preferred, that is basically why things tend to thermal equilibrium. Reading: equilibrium = the rule's preferred pattern (an attractor reached from generic closed starts), not a statistical/entropy argument (cf. entropy is context); the vacuum is that pattern at the floor, temperature its version at higher fill / context (Saha family). Test for a swap rule: different closed starts (same total) -> the same pattern? approach rate = thermalisation; its spectrum = blackbody / Casimir check.
Philip 12-12: talk in energy, not temperature (temperature is sometimes a composite: friction / pressure). So: the preferred pattern at higher energy (fill), not 'temperature'.

## Swap rule: vacuum as a preferred switching pattern (gate/swap.py, swap_period.py)
Closed box (n 16, 8192 sites), energy E 2048 counts above the floor (0.25 per site), nothing created or deleted. Each site's partner =
its most willing neighbour (largest count difference); a pair forms only if both pick each other; the fuller gives ceil(d/2) (so a
difference of 1 swaps: the on-off quantum, larger differences halve each exchange).
- Ties freeze (swap_none_*.log): with integer counts and 14 neighbours "most willing" is almost always tied; ties -> no exchange ->
  every start (random, pile, two piles, staggered, half) frozen from t 0 = absolute zero again.
- Ties broken by the wider state (the neighbour whose own 14 neighbours hold less is the more willing; swap_ctx_*.log):
  random and half-box starts equalise to all excess as isolated single counts (levels 1 and 2 only), then ~1000-1170 pairs swap
  every step, forever, in an exact cycle: period 4 (random) / 8 (half). An active vacuum-like state at this energy: on-off pairs,
  nothing at rest, no drift (conserved). Occupied neighbours fewer than random (hex links 3376 vs ~4270 expected).
  Not one preferred pattern yet: the two starts end in different cycles (period 4 vs 8, sublattice split 0.255/0.245 vs 0.26/0.24).
- Piles (single, two, pile + rough spread) stay frozen: the pile's 14 neighbours are equally willing by symmetry, two-cell context
  doesn't break it. A perfectly symmetric concentration cannot decide (imposed symmetry; 'no perfect circles').
Energy x box scan (gate/swap_scan.py, swap_scan.log; periodic boxes n 16/20/24 = 8k/16k/28k sites, starts random / half; ties by context):
NOTE: 'half' start is capped at n^3/2 sites per sublattice, so its fill-1.0 rows really hold fill 0.5 (duplicates) -- ignore them.
- Strongly start-dependent: fill 0.5: half -> exact period 2 with 0.2-0.75 swapping pairs per count; random -> 0.01-0.02 per count,
  periods 2-12. fill 0.1: half 0.30-0.39 per count (no repeat in 600), random 0.04-0.06 (period 12-24).
- Box-dependent: periods 4 / 12 / 12 (random, fill 0.25) and 8 / 24 / 24 (half); half fill 0.5 activity 0.75 / 0.20 / 0.50 per count
  for n 16 / 20 / 24 -> the final cycle fits the box (the feedback Philip warned of), not a rule property.
- Non-monotonic in energy: random fill 1.0 FREEZES (period 1, no swaps; levels floor+0/1/2): more energy, less activity.
Reading: with whole counts and 14 neighbours, 'largest difference' ties almost everywhere; what moves is decided by how ties break,
so the state is set by the start and the box, not preferred by the rule. No preferred pattern yet. The deciding quantity needs more
resolution than the count difference -- or the on-off phase itself (part of the current state: in step / out of step) decides.
Philip 12-12: vacuum is equilibrium; Saha with particles infinitely apart is basically what vacuum is. So the vacuum is not designed directly: it is the dilute limit of the rule's equilibrium family. Test shape (Saha-like): bound (pile) vs free (singles) fraction against density at fixed energy per count; Saha: dilute -> free wins. Prerequisite: a rule with a preferred equilibrium at each density (the swap rule's ties prevent it so far; piles can't even move).
Philip 12-12: we don't know the pattern is across individual switches; vacuum could be clumps / islands of on/off. So: don't impose a per-site stagger; start from mixed phases, measure the equilibrium's island size (correlation length) as an output, box >> island size. Islands also break the symmetry tie (boundaries give direction); activity would live at island walls (cf. 12-06 walls need unpaired cells).
Philip 12-12: factor in the scale: cell ~1e-44 m vs the smallest known things (electron point-like below ~1e-18 m = 1e26 cells; proton 0.84e-15 m ~1e29 cells; Planck 1.6e-35 m ~1e9 cells). So vacuum islands of anything up to ~1e26 cells are invisible to every measurement; a 32-cell box is rule-level only. What the automaton can deliver: whether islands form and how their size SCALES (box-independent constant in cells vs growing with box / energy), feeding the coarse vacuum coefficients -- not a physical island size.
Philip 12-12: think about the largest radio wave, to decouple from the discrete scale. Numbers: shortest observed photon ~1.4 PeV (LHAASO) = 9e-22 m (~1e23 cells); longest EM waves: Schumann 7.8 Hz = 3.8e7 m, magnetospheric Pc5 pulsations ~2-7 mHz = 4e10-2e11 m; in space the medium cuts off long waves (plasma frequency: ISM ~1.6 kHz = ~190 km, solar wind ~20 kHz = ~15 km, ionosphere up to ~10 MHz). Same c across ~32 decades; vacuum dispersion bounded (GRB 090510: linear scale > E_Planck). So the coarse photon must be scale-free over >= 32 decades: cell size enters only through corrections that vanish at both ends; the long-wave end is cut off by context (plasma), not by vacuum structure; vacuum islands, if they couple to light at all, must be << 1e-21 m or not disperse it.

## Moving counts: lattice gas on Kelvin (gate/lg.py)
Symmetry argument first: a lone count on an even floor has 8 equally willing neighbours; no rule symmetric under the lattice can pick one,
and the on-off phase only separates mirror images, not the 3-fold choices of 3D. So direction must be in the state: counts move along the
14 Kelvin directions (at most one per direction per site), rest counts form the cell (floor 1, cell size = rest + moving). Collisions are
deterministic AND symmetric with no tie-break: (a) two movers with a unique alternative of the same count and momentum swap to it
(hex pair <-> square pair, 'swap2'); (b) movers meeting with zero net momentum stop into the cell (capacity fills); (c) a cell holding
>= T above the floor with no movers releases a symmetric splash (all 6 square, all 8 hex, or all 14 directions). Count and momentum
conserved exactly. Closed periodic box. No phase needed.
- Fill <= 2 per site: frozen (everything stored below threshold; absolute zero again at low energy).
- Splash all-14 at T 14: frozen even at fill 1 (energy sinks into cells, never released).
- Square splash at T 6, fill 3-6: ONE equilibrium from every start (random rest, random movers, half-box): moving fraction 0.17 / 0.58,
  stop / splash / swap rates within a few %, box-independent (n 24 vs 16 per-site rates 0.0065 vs 0.0069 stops, 0.00225 vs 0.0024
  splashes). The cells hold a fixed 2.50 per site at every fill 3-6, the rest moves: moving fraction = 1 - 2.5/fill (0.167, 0.375,
  0.500, 0.583 predicted; 0.166, 0.375, 0.500, 0.575 measured). Hex splash at T 8: cells hold 3.48 = (8-1)/2. So stored capacity is fixed
  by the release rule; above it, energy is carried, not stored (the puddle: limited capacity, conduit for the rest). No islands at these
  fills (fill autocorrelation ~0).
- Fill 8-9: lock-in, start-dependent (moving 0.33 vs 0.67), every site stopping and splashing in step; fill 8 shows alternation
  (lag-1 autocorrelation -0.13): an on-off pattern appears at high energy but is not preferred (depends on the start).
Reading for Saha: in this rule the dilute limit freezes, so the vacuum is not 'fill -> 0' but would have to sit in the active window:
a base energy above the cell capacity, where the lattice runs as a conduit. Particles = departures from that base.
Forced switch (Philip 12-12: does forcing a switch cause a ripple? then: maybe that's to come / maybe aphysical; gate/ripple.py, twin
runs from the same fill-4 equilibrium, n 32, one relocation of stored counts in the copy, count and momentum still conserved):
- 1 stored count moved to a neighbour: NO ripple. The two sites stay different forever (t 40), nothing else changes: stored counts
  are inert to passing movers (by symmetry + momentum a lone mover can't interact with a cell), so a sub-threshold change just sits.
- 5 counts moved (neighbour then holds 9 >= release 6): dormant until t ~22 (a release waits for a moment with no mover in the cell),
  then the twins diverge explosively: differing sites 14 -> 99 -> 779 -> 3684 -> 10016 (t 24-40), reach ~1.2 cells/step, fastest along
  the square axes ([100] 19.7, [111] 14.8, [110] 12.2 at t 40). Signed count difference per shell: no coherent pulse, sign-alternating
  and growing (shell sums up to +-278 by t 48 from a 5-count move). Chaotic divergence inside a light cone, not a ripple.
Reading: neither response is a ripple. Small = inert (no propagation at all), large = scrambles everything it reaches (the change grows).
A physical ripple would travel at the front speed and fall off. Likely aphysical in this rule: cells don't feel passing flow (no
pressure), and releases amplify instead of spreading a fixed amount.
Philip 12-12: possibly an activation energy: if there are islands they likely push back, so all-or-nothing; a fringe might switch briefly during an interaction (then return). Reading: inert below threshold can be physical; what's wrong is the irreversible cascade above it -- the rule lacks island cohesion / restoring. Candidate class: energy-conserving deterministic Ising automaton (Q2R, Vichniac / Pomeau 1984): a cell switches only if it costs nothing (exactly half its 8 hex neighbours on) -> only fringe cells can switch, interiors can't (activation), sublattices update alternately (the on-off base), energy = on/off boundary count, conserved; islands with walls; island size set by energy (large at low energy, scale-free near a critical energy).

## Q2R on Kelvin (gate/q2r.py, q2r_ripple.py): a cell switches only if it costs nothing (exactly 4 of its 8 hex neighbours on)
Sublattices alternate (the on-off base emerges); energy = number of unlike hex bonds, conserved exactly; deterministic, no ties.
- Scan (q2r_scan.log, n 32, 4000 ticks): activity rises steeply with energy (flips per site per tick 0.0000 at energy 0.04 -> 0.27 at
  0.50). NOT one equilibrium per energy: from a uniform start plus sprinkled flips the state stays magnetised (|m| 0.76 at energy 0.21)
  with no islands (correlation length 1: the sprinkle just freezes, known Q2R non-ergodicity at low energy); from a two-domain slab at
  the same energy it keeps its two walls (|m| ~0, length 6-9 = box-scale slab). Islands only if imposed.
- Forced flip (q2r_ripple.log, slab state): interior site (cost 8 bonds) stays flipped forever, nothing else changes -- activation
  (all or nothing) but no pushback: the defect is frozen in. Fringe sites: mostly the same; at low energy (0.04) a near-balanced fringe
  flip (3 or 5 of 8 alike) spreads ALONG the wall (up to ~1500 differing sites, max reach 22 = across the wall plane) without entering
  the islands; the forced site itself restores at times. So disturbances are confined to fringes, as Philip suggested, but nothing
  restores an island interior.
Reading: Q2R gives activation and fringe-confined switching, but no pushback (energy has nowhere to go) and no islands of its own.
Next candidate: give each cell a store (capacity) that can pay for or absorb a flip (Creutz-type: switch if the cell's store covers
the cost) -- the store = capacitance, the switch = on/off: an interior defect can then flip back by parking its cost in the store,
if the store has room (pushback with a capacity limit).

## Creutz-type: switch if the cell's store (capacity 8 or 16) covers the cost (gate/creutz.py, creutz_q*_c*.log)
Energy = walls (unlike hex bonds) + stores, conserved exactly. Three starts at the same total energy, n 32, 4000 ticks:
- total 1.32 per site (cap 8): random spins / empty stores -> walls 0.42, stores 0.90; ordered spins / full stores -> walls 0.002,
  stores 1.32, frozen ordered (|m| 1.00); two-domain slab -> walls 0.21, stores 1.11, slab kept. Same at every energy 0.2-1.75 and
  both capacities: three different end states. Ordered starts never melt: an interior switch costs 8, stores hold ~2 each and do not
  move, so no cell ever gathers enough (activation without a way to gather the energy).
Reading: stores that stay put lock each start into its own state; energy has to be able to move between cells for one equilibrium per
energy (and for islands to form on their own). That is the morning's moving-count / gate ingredient.
Philip 12-12: there may be what looks like asymmetry between islands/zones, but zoomed out it is likely part of a larger pattern. Test: anisotropy (e.g. [100] vs [111] front speed, block-to-block asymmetry) should shrink on the coarse ladder L 1 -> 3 -> 9.

## Scale ladders on the lattice gas (gate/scale.py, wave.py; fill 4, square splash 6, n 81)
Coarse ladder (scale_coarse_n81.log), blocks of L^3 cells: variance per site L1 4.28, L3 4.26, L9 4.68, L27 8.78 (27 blocks only,
unreliable); neighbour correlation ~0 to L9. So L1 and L3 agree, deviations appear only toward the box scale (converges toward the
discrete end, as Philip expected). Block response to the block Laplacian, as an effective diffusivity at lag L: 0.05, 0.17, 0.71, 4.8
-- grows ~L: transport is NOT diffusive at any scale here, so a diffusion-form coarse rule has no converging coefficient.
Feature ladder (twin runs, excess = bump run minus twin; scale_feat_w*.log, wave_w*.log): a bump of +2 per site of width w spreads
with <r^2> growth identical for w 3, 9, 27 up to t 16 (0.2, 2.5, 18, 110 at t 2-16), then ~0.57 t^2: ballistic, not diffusive.
Radial profile (mean of 3 seeds): w 27 forms an outgoing compression shell (peak r 19.5 -> 28.5 -> 34.5 at t 32-48) with a
rarefaction (negative) core behind it: a sound-like wave, the ripple the micro view could not show (micro twin difference is chaotic,
the block-averaged excess is coherent). Front edge ~0.75 cells/step for w 9 and w 27 alike (rule-set speed, independent of feature
size). w 9: same shell, weaker; w 3 (54 counts): no coherent shell, lost in the chaotic twin difference -- the cell scale showing.
Caveats: front by eye from 3-cell shells; box 81 so t <= 48 before images meet; 3 seeds.
Anisotropy vs scale (gate/aniso.py, n 162, w 27 x3 seeds, w 81 x2; aniso_w*_s*.log/.npy): mean radius of the excess beyond the bump
in 0.97 cones around [100]/[110]/[111], blocked at L 1, 3, 9.
- Blocking the observation changes nothing (L1 = L3 to ~1%; L9 noisy, few blocks): anisotropy is in the propagation, not the view.
- With distance travelled it fades (w 27): advance along [100] vs [111] ~17% more early (t 8-24), ~4% by t 80 (57.6 vs 55.4 cells
  from t 8); [110] slightly ahead late. w 81: advance [100] 14.4 vs [111] 12.5 at t 48 (still ~15%, less travelled).
- Metric is crude (mean radius mixes shell and core); a threshold front per cone in a larger box would be cleaner.
Reading: consistent with Philip's 'zoom out = part of a larger pattern' in the sense of travel distance (the cube-axis lead dilutes as
the wave spreads), not observation blocking.

## Moving stores (gate/creutz2.py): Creutz switching + store transfer
v1 (give 1 to every neighbour >= 2 lower, only if the store covers all of them): never moves (stores ~1, up to 14 lower neighbours),
same three start-dependent states as Creutz.
v2 (each tick one face direction, cycling the 14: 1 count crosses it if >= 2 lower; deterministic, conserving, isotropic over 14 ticks):
stores flatten to differences < 2 (max 2-4), then everything freezes (switches 0). Walls drain into stores: at total 1.75 all three
starts end ordered (|m| 0.99, walls 0.01-0.05); at 1.32 random keeps walls 0.45 (|m| 0.89), ordered and slab end ordered (slab walls
0.125 -> 0.006); at 0.62 start-dependent. So mobile stores give a preferred pattern at high energy -- uniform stores, no walls, one
sign (set by the start) -- but it is dead: smoothing removes every concentration, nothing can pay an activation.
Reading: down-gradient flow is the wrong store motion (it is diffusion: flattens). Needs build-then-release (Philip: charge builds
before it jumps): a store passes on only when full, like the morning's gate with hysteresis.

## Build-and-release (gate/creutz3.py): a store at >= 8 gives 1 to each of its 8 hex neighbours (sandpile topple, symmetric, no ties);
a cell switches if its store covers the cost. Energy = walls + stores, conserved exactly. Starts random/ordered/slab at equal energy.
- E >= 3.5 per site (n 32): ONE equilibrium from all starts: walls, stores, switch and release rates agree to ~3 digits at E >= 4
  (E 4: walls 1.30, switches 0.487, releases 0.046 /site/tick). Disordered (|m| ~0), island length 1 well above threshold.
- Below threshold: every start ends fully ordered (|m| 1, walls 0) with all energy in stores below 8: frozen (no switching). The
  random start orders itself completely -- a frozen ordered state, i.e. absolute zero again below E_c.
- Threshold (8000 ticks): n 16 inactive to 3.45; n 32 active from 3.40; n 64 from 3.35 (E_c falls with box: small boxes fall into
  the frozen state more easily). Activity jumps 0 -> ~0.19 switches/site/tick (looks discontinuous). Islands grow toward threshold:
  n 64 length 5-6 at 3.35, 3-4 at 3.40, 3 at 3.45; n 32 3 at 3.40. |m| 0.1-0.3 near threshold (islands of both signs).
Reading: first rule with an active equilibrium independent of the start AND islands whose size grows toward a threshold. Open: whether
the threshold is sharp/discontinuous (then islands finite) or critical (scale-free); needs larger boxes + longer runs; forced switch next.
Threshold, n 128 (8000 ticks): 3.5 islands 2, 3.4 islands 4, 3.35 islands 5-6 (n 64 at 3.35: 6 -- box-independent at fixed E, so a
finite island size set by energy), all starts agree. 3.3: random start still active (walls 0.20, |m| 0.79, islands 7), ordered start
frozen -> start-dependent coexistence at 3.3 (hysteresis: looks like a discontinuous transition; or a slow freeze). E_c falls with box
(3.40 / 3.35 / <= 3.30 for n 32 / 64 / 128).
Forced switch (gate/forced3.py, n 64, cost paid from the cell's own store, twin comparison):
- E 4.0: interior flip (cost 8) and unstable flip (gain 4) HEAL EXACTLY: the cell flips back next tick, its store is refunded, and
  the twins are identical again by t 4 (0 differing sites to t 200). Fringe flips (6, 5, 4 of 8 alike) spread and scramble the whole box
  (~7e5 differing by t 200, growth ~x10 per 16 ticks).
- E 3.4 (near threshold): every forced flip spreads, interior included (cell back in step at t 2-9, but neighbours already reacted).
Reading: all-or-nothing pushback exists -- an interior defect is expelled with exact restoration -- but only away from threshold;
at fringes (and everywhere near threshold) a single switch is amplified across the box (micro chaos, as in the lattice gas). Whether a
coherent coarse ripple sits on top of that (as in the lattice gas) is untested here.

## 4pi (Philip 12-12: expect 4pi somewhere -- an area of effect in equal proportions in all directions) (gate/fourpi.py)
(1) Lattice geometry: BCC sites within r / (density 2 x r^3/3) = 12.19 (r 2), 12.586 (4), 12.554 (8), 12.573 (16), 12.563 (32),
12.572 (64), 12.565 (120) -> 4pi = 12.566 to <0.1% from r 4, oscillating and shrinking. Pure counting, no pi put in. Baseline.
(2) Rule (lattice gas wave, twin excess, 3 seeds, n 81): Omega = shell total / (per-site excess along a direction x density x shell
volume/3), = 4pi only if isotropic. w 27: t 8 [100] 13.6 [110] 12.7 [111] 12.2 (around 4pi); t 24-48 [100] 10.2-11.1, [110] 13.4-14.3,
[111] 14.0-14.9: the excess carried along the cube axes stays ~20% above average, [111] ~12% below; no convergence toward 4pi by t 48
(box 81 limits travel). w 9: too noisy (signal small vs the chaotic twin difference), unusable.
Reading: 4pi emerges exactly from the lattice's counting, but this rule's spread is anisotropic at +-15-20% (the pi_eff-type defect
of the rule, not of the lattice). Signpost: lattice gases need extra symmetry for isotropic flow (Frisch-Hasslacher-Pomeau 1986; 3D
needs the FCHC projection) -- the Kelvin 14-direction gas with unequal hex/square speeds is not tuned for it.
Philip 12-12: 'lattice gases? seems tautological' -- agreed: the lattice gas has moving counts with fixed directions and momentum built in, so sound-like waves and a direction bias are what was put in, and citing lattice-gas isotropy theory only names it. The lattice ball count -> 4pi is near-tautological too (any lattice's count -> volume). The non-tautological 4pi test is on a rule with no directions or velocities in its state: build-and-release (creutz3).
4pi on build-and-release (fourpi.py wave w seeds E; energy density = store + half the cell's unlike hex bonds; 6 seeds, n 81, bump +2 in
the stores): w 27, E 4.0: Omega per direction averaged over t 8-192: [100] 12.55, [110] 12.74, [111] 12.56 (4pi 12.566; scatter +-4%,
no persistent bias). E 3.4: [100] 12.25, [110] 12.87, [111] 12.84 (~2.5% more excess along the cube axes near threshold). w 9: noise.
Spread is slow (excess reaches r ~31 by t 192): diffusive, not a wave. Caveat (tautology check): for diffusion, any rule with the
lattice's cubic symmetry gives an isotropic coarse spread at leading order (a 2nd-rank tensor with cubic symmetry is isotropic), so
4pi here is largely guaranteed by the symmetry; anisotropy can only show at higher order / short range (the 2.5% near threshold).
The lattice gas's 20% bias came from its ballistic regime, where the built-in directions matter. What the rule itself decides here:
diffusive spread, not a wave.

## pi from scales (Philip 12-12: model a sphere with coarse cells, quantify the error vs pi, shrink toward 1e-44; then: no cells needed, just the scales)
- Count (volume) measures converge: lattice-point error |N - V| ~ r^(1+eps) (3D sphere problem; proven <= r^(21/16)), so relative
  error ~ (ell/r)^~2. BCC check above: 3.05 at r 2, within 1e-3 from r 4. Proton r/ell ~ 1e29 -> ~1e-58; shortest photon ~1e23 -> ~1e-46.
  No 'discrete pi' survives at any physical scale; at r ~ few cells the value is not a constant (depends on r and centre).
- Boundary (face-count) measures never converge: exposed face area per unit true area with normal n = sum over bond families of
  rho |n.b| A_f; orientation average |n.u| = 1/2 and the centre-pyramid decomposition sum_fam A_f |b| = 3 V_cell give 3/2 for ANY
  space-filling lattice of cells (cubes or Kelvin alike). So a face-counting area gives pi_eff = 3pi/2 = 4.71 at every scale,
  refinement does not help (staircase). Consistent with 'faces are anchors, not paths'.
Cell check (gate/pidisc.py, 20 random centres): volume pi_eff 2.94 (r 1), 3.173 (2), 3.1348 (4), 3.14172 (8), 3.14131 (16), 3.14174 (32), 3.14164 +-0.00012 (64) -> pi; surface pi_eff 4.18, 4.66, 4.68, 4.709, 4.711, 4.713, 4.7126 +-0.0008 (64) -> 3pi/2 = 4.7124. Derivation confirmed.

## Threshold: abrupt or critical? (gate/creutz3.py, n 128, 12000 ticks, logs gate/hyst_n128_E*_{random,ordered}.log)
| E | random start | ordered start |
|---|---|---|
| 3.25 | active to t~3000, frozen by 6000 (fully ordered) | frozen |
| 3.30 | active all 12000: switches 0.088 -> 0.057/site/tick (levels off from t 6000), walls 0.10-0.26, \|m\| 0.64-0.91, islands 5-10 | frozen |
| 3.32 | active: switches 0.16, walls 0.45-0.51, islands 7-8 | melts, same state (switches 0.156, islands 7-9) |
| 3.35 | active: switches 0.193, walls 0.57, islands 5-6 | same (0.193, islands 5-6) |
- Every frozen state is fully ordered with all stores <= 7: then no store can topple (needs 8) and no switch is affordable (cost 8), so it is absorbing; such states exist at any E up to 7. The threshold is dynamical (whether the activity reaches one), as in fixed-energy sandpiles.
- Start dependence only at 3.30 (random active, ordered frozen); from 3.32 both starts reach one state.
- Activity per site drops 0.19 -> 0.16 -> 0.06 -> 0 over E 3.35 -> 3.25: steep. Near E_c the active state is mostly ordered with active islands moving through it.
- Island length stays 5-10 near E_c in a box of 128: it does not grow toward the box. No sign of scale-free (critical) islands at this resolution; reads as an abrupt threshold between 3.25 and 3.30 (n 128). A finer E grid in 3.25-3.30 would be needed to tell a jump from a steep continuous onset.

## Item 2: a wave without built-in directions -- refractory build-and-release (gate/wave3.py)
Rule: build-and-release, plus a cell that released cannot release again for `rest` of its own turns (its store waits; energy conserved exactly).
The state of a cell includes that count, not a record of the past. Background: ordered walls, stores random with mean `fill` (cap 7), so
nothing moves until a bump (+8 within r 1.5).
- n 48, fill 6: rest 0 -> a filling ball (everything behind the front keeps releasing, p10 of release radius barely grows);
  rest 1 or 3 -> a thin travelling shell (p10-p90 ~6 cells), constant speed. Rest 1 and 3 are the same. Front speed does not depend on rest.
  Released stores >= 8 that must wait make switches affordable, so the shell leaves walls behind (disorder in its wake).
- n 96, rest 1 (logs gate/wave3_n96_f*_r1.log; the box wraps at r 48, so use t <= 48). Mean release radius by direction at t 48:
  | fill | [100] | [110] | [111] | [111]/[100] |
  |---|---|---|---|---|
  | 4.5 | 6.6 | 6.9 | 6.1 | 0.92 (slow, patchy; t 96: 15.0 / 13.1 / 11.4) |
  | 5 | dies by t 16 | | | |
  | 5.5 | 14.2 | 22.6 | 24.8 | 1.75 |
  | 6 (uniform, all 6) | 20.6 | 16.1 | 13.6 | 0.66 |
  | 6.5 | 22.2 | 27.6 | 28.3 | 1.27 |
- Reading: a disturbance now propagates as a shell, but its shape is the lattice's. At 5.5 the front runs at the hex-hop limit
  (0.5 cell per tick on each axis, so the reachable region is a cube with corners on [111]: ratio sqrt3 = 1.73, measured 1.75).
  A uniform background gives a different crystal shape (fast along [100]). No fill gives a round front. 4pi fails here: the
  speed is the lattice's maximum, not something the rule chooses. Only near the dying threshold (4.5) is it near-isotropic, and
  slow and patchy there.

## Item 1b: coarse ripple on build-and-release (gate/ripple3.py, n 81, 4 seeds, twin runs, bump +2 in the stores; logs gate/ripple3_E*_w*.log)
- w 27 (r 13.5), E 3.4 and 4.0 alike: the excess profile stays peaked at the centre and spreads outward monotonically. No shell
  leaves, there is no rarefaction core and the peak never moves out. <r^2> of the excess: 113 (t 4), 124 (16), 142 (32), 183 (64), 259 (128),
  384 (256) at E 3.4; 357 at E 4.0 by t 256. Growth is roughly linear in t from t 64 (~1 per tick, D ~ 0.17 cells^2/tick): diffusive.
  Near threshold (3.4) and well above (4.0) are the same.
- w 9: the same shape; it falls into the twin-difference noise by t 128.
- Verdict: build-and-release carries a disturbance only by diffusion. It has no coarse ripple at either energy.

## Item 3: Saha on build-and-release -- is anything bound? (gate/saha3.py, island census; logs gate/saha3_n96_E*.log, gate/saha3_n64_E*_g*.log)
Census of minority-spin islands (connected over hex bonds) after 3000 ticks, 20 samples, by size class, and the share of each class's
sites still minority a gap later (chance level = the minority fraction).
- n 96, E 3.3-5: minority fraction 0.15 (3.3), 0.35 (3.32), 0.44-0.50 (3.35+). Both orientations span the box: 95-99.6% of minority
  sites are in one 256+ domain. Detached islands are few (singletons 10-18 per 1e4 sites; 2-3 sites 7.5 -> 1.6 per 1e4 from 3.4 to 5).
  After 50 ticks every class is at chance (e.g. 3.4: 0.47-0.49 vs minority 0.47): nothing keeps its place for 50 ticks.
- n 64, short gaps: after 2 ticks only 0-4% of singletons and 2-15-site islands remain (E 3.4 and 4.0). Small islands are one-tick
  flips that go straight back, not objects. Only the spanning domains hold (0.75 after 2 ticks at 3.4), and they reach chance by ~10-50.
- Verdict: the active base has no bound objects. It is two interpenetrating spanning domains plus blinking single flips. There is no
  bound/free split, so there is nothing to count for Saha. Below E_c the only state is the absorbing ordered one (all bound, no activity).
  So this base gives either everything frozen or nothing bound. Saha needs a rule in which a local structure costs something to undo
  (structure = blocked dissipation); build-and-release has no such cost.

# Handover summary (moved from agent.md, 2026-12-16)

## A-9. 2026-12-12 (details: exp/2026/12/12/status.md, code exp/2026/12/12/gate/)
Rules tried for a vacuum with a preferred pattern (closed periodic box, exact conservation, no ties/randomness in the rule):
gate/hysteresis (scale-free bursts, box cutoff), swap (start-dependent), lattice gas lg.py (one equilibrium at fill 3-6, coarse wave,
~20% cube-axis bias -- Philip: tautological, directions built in), Q2R (activation, no pushback), Creutz stores (start-dependent),
mobile stores (flatten, freeze), build-and-release creutz3.py (BEST: one active equilibrium above E_c ~3.3-3.4 per site, frozen
ordered below, islands grow toward E_c and are box-independent, interior forced flips heal exactly at E 4, fringes scramble).
pi: cell counts -> pi (error ~(ell/r)^2, invisible at physical scales); face-counted area -> 3pi/2 for any space-filling cells.
Evening (TODO 1-3 done):
(1) E_c (n 128, 12000 ticks): 3.25 random dies, 3.30 random active / ordered frozen, 3.32+ both starts one state. Frozen states
(ordered, stores <= 7) are absorbing at any E; islands stay 5-10 near E_c (not scale-free) -> abrupt, E_c 3.25-3.30 (finer grid
would separate jump vs steep onset). Coarse ripple (ripple3.py): purely diffusive at E 3.4 and 4.0, D ~0.17, no shell.
(2) wave3.py: build-and-release + refractory (a released cell waits `rest` own turns) -> thin constant-speed shell, conserving, but
lattice-shaped: fill 5.5 runs at the hex-hop limit (cube, [111]/[100] 1.75 ~ sqrt3), uniform fill 6 axis-led, near-round only at
fill 4.5 (just above dying, slow, patchy). 4pi fails: speed is the lattice's maximum, not chosen by the rule.
(3) saha3.py island census: active base has NOTHING bound -- two spanning domains + one-tick blinking flips (96-100% of islands
<=15 sites gone in 2 ticks). Below E_c all frozen. No bound/free split -> no Saha on this base.
Conclusion: the missing piece for both 2 and 3 is a rule in which undoing a local structure costs something (structure = blocked
dissipation); bound islands might also carry a slower, rounder front.
NEXT (Philip to choose): (a) design such a rule, or (b) TODO 4: A-8 leftovers (bath30 states exp/2026/12/11/flow/states/bath30_t*.npy,
derive coarse refraction form, PR #12 housekeeping).
Note: a `pgrep -f name` watcher matches its own command line and never ends -- wait with `wait` in the launching command instead.
