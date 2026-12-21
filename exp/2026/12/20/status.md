# 2026-12-20

Resume of agent.md item 0 (photon as a cycling pressure system). Plan: (3) inversion check on s <= 1 mover runs; (2)
crossing-packet Furry test (vacuum nonlinearity must be even and vanish for one plane wave); (1) canal from something carried
between partners = discuss first. Code still in exp/2026/12/18/relax (mover3d, pinch3d) and exp/2026/12/19 (cyl3d, canal, slab3d).
Built cross3d.py (exp/2026/12/20): two compression packets crossing at 90 deg in the periodic BCC net; scattered = run(A+B)
- run(A) - run(B) (energy share, linear-energy measure), and single-packet self-change = run(2A) - 2 run(A). Rules: linear,
even (b e^4/4), odd (g e^3/3). Exponent of share vs amplitude separates 3-wave (A^2) from 4-wave (A^4).
Trial (m 16, odd g 5, A .02): crossing share 9e-5, single self-change 2.8e-3 -> a strain-based nonlinearity changes a lone
packet MORE than the crossing does: fails the Euler-Heisenberg form (lone plane wave must feel nothing).
Form that would pass: EH's invariant E^2 - B^2 is (electric - magnetic) energy density; the net's analogue is (kinetic -
strain) energy density, which vanishes pointwise for a single one-way travelling wave (equipartition) but not where waves
cross or stand. A nonlinear term ~ (T - U)^2 (and a cross term as the E.B analogue) is the even, single-wave-blind kind.
It mixes momenta into the energy (non-separable): needs an implicit / symplectic step. Candidate build after this run.
Running: inversion check (s 1 push+link, column, flux k .2) and crossing m 32 for linear / even b 100 / odd g 10.

## Crossing packets (runs/cross/{linear,even,odd}.log; m 32, 90 deg, lambda 6, width 3)
rule | crossing-made share at A .01 / .02 / .04 (exponent) | single-packet self-change share (exponent)
"linear" springs | 5.5e-7 / 2.2e-6 / 8.8e-6 (+2.00) | 1.0e-5 / 4.1e-5 / 1.6e-4 (+1.99)
even b 100       | 3.9e-6 / 5.4e-5 / 7.6e-4 (+3.81) | 6.7e-4 / 9.9e-3 / 1.3e-1 (+3.80)
odd g 10         | 1.4e-4 / 5.9e-4 / 2.8e-3 (+2.17) | 6.0e-3 / 2.7e-2 / 1.2e-1 (+2.15)
-> (1) the "linear" net is NOT linear: cell volume (cubic in positions) and edge length are nonlinear in the displacements, so
the elastic net has a built-in ODD (A^2, 3-wave) mixing -- geometric nonlinearity. It violates Furry by construction.
(2) every rule changes a lone packet 15-170x more than a crossing does: all fail the EH "single plane wave feels nothing".
(3) the even rule's A^4 dominates once b e^2 is large, but the geometric A^2 sits underneath.
Reading: a position/displacement net (cells that move) cannot be the vacuum's field layer if light-by-light must be even and
single-wave-blind; the field layer needs variables whose energy is exactly quadratic (Maxwell / Yee-type bond and loop
patterns, as 12-14/15), with the nonlinearity added in the (T - U)^2 (E^2 - B^2)^2 form. Cell motion (sizes, positions)
then belongs to the slower structure layer (content, footprints), not to light itself. Caveat: measure = linear-energy of
the difference field at the end; packets also self-steepen, so the "self-change" includes ordinary nonlinear steepening.
Inversion check, s 1 (runs/inv_*.log, m 48, 30 spacings):
push s 1, link a 2 (uniform net): min -0.55, max +0.37, 0 inverted -> the s 1 link / matched / push / long-path / strength
  results (12-18/19) stand.
flux k .2, a 1, no push: min -0.85, 12 cells below -0.8, 0 inverted -> flux / held / speed-sweep footprints stand (stressed
  near the content).
soft column rc 3 x.25, s 1: min -1.26, max +1.27, 44 INVERTED (116 below -0.8) -> the column runs (12-18 spacing 13/10/9.3,
  jet-rule match, 12-19 column-edge necking) are on a partly broken net in the soft core; treat as suspect. Rerun at s .5 or a
  less soft column (x.5) with the extremes printed before using them again.

## Field lattice with g (T - U)^2 (ehlat.py; bond rates v on edges, loop sums on faces, energy 1/2 sum v^2 + 1/2 sum loop^2
exactly quadratic; nonlinearity g sum_nodes (T - U)^2, T/U = node-averaged kinetic/loop energy; implicit midpoint variational
step, fixed-point solve; packets transverse (divergence projected) and one-way (positive lattice frequency))
Check m 32 lambda 4: g 0 crossing share 8e-31 (exactly linear: no geometric mixing, unlike the cell net). g 1: crossing share
7.1e-6 / 1.1e-4 / 1.8e-3 at peak bond rate .05/.1/.2, exponent +4.00 (pure 4-wave, Furry satisfied by construction); full
energy drift <= 1.5e-4. But lone-packet self-change still ~10x the crossing (exponent +3.93): at lambda 4 the T/U staggering
(half a spacing, half a step) breaks the pointwise cancellation at O(k^2), and a finite packet is not a plane wave (O(1/(k sigma)^2)).
Running: lambda 6/8/12/16 at sigma .6 lambda (lattice part), sigma .4/1.0 lambda at lambda 8 (envelope part), dt .2 (runs/eh/).
Running: column reruns at safe settings (runs/col/: x.25 at s .25/.5, x.5 at s .5/1, uniform s .5), extremes printed.

## Column reruns at safe settings (runs/col/; m 48, v 1.5, radius 3, swirl 1; all 0 inverted)
column / s | min, max vol change | squeeze sign pattern | full-cycle spacing
x.25 / .25 | -.36 +.18 | ------+++---++++-------++++ | 8.5
x.25 / .5  | -.66 +.38 | ----------++++++-------++++ | 13 (same as 12-18)
x.5  / .5  | -.47 +.28 | --------+++-------+++---+++ | 8
x.5  / 1   | -.98 +.65 (16 cells < -.8) | --------+++--------++-+-++- | 5.1
uniform / .5 | -.41 +.20 | --+------------------------ | none (one recoil)
-> STANDS: the edge between two contexts makes the repeating squeeze/stretch chain (every column run repeats, the uniform net
does not), now on intact nets. 12-18 s .5 (13) was intact and reproduces.
-> NOT SUPPORTED: "spacing shortens with strength" (x.25: 8.5 at s .25, 13 at s .5; the s 1/2 points were on broken nets) and
the jet-rule match (9.8 vs 10 came from the broken s 1 run). Zero-crossing spacing from 2-3 crossings is too rough for trends.
Softer column -> longer spacing at s .5 (13 vs 8), same direction as the jet rule (9.8 vs 4.6 with inside along-speeds .9 / 1.27),
ratio 1.6 vs 2.1: loose. The 12-19 column-edge necking was s 1 x.25: still suspect, not rerun.
Result (runs/eh/*.log; g 1, sigma .6 lambda unless noted; ratio = lone-packet self-change share / crossing-made share):
lambda (spacings) | crossing share at .05 | ratio
4 (m 32)  | 7.1e-6 | 10
6 (m 48)  | 9.6e-6 | 1.3
8 (m 64)  | 1.0e-5 | 0.23   (dt .2: 0.17; sigma .4 lambda: 1.8; sigma 1.0 lambda: 0.10)
12 (m 96) | 1.06e-5 | 0.020
16 (m 128)| 1.08e-5 | 0.0040
All: crossing exponent +4.00, energy drift <= 1.5e-5.
-> the crossing share converges (1.0-1.1e-5, independent of lambda: a property of the rule), the lone-packet self-change falls
~ (spacing/lambda)^6 (fit 8->16: -5.9): it is a lattice artefact (staggered T/U, plus the packet's shortest components), the
rule itself is single-wave blind. A quadratic bond/loop field + g (T - U)^2 reproduces both EH requirements: even (A^4, no
3-wave) and a lone wave untouched in the fine limit. The moving-cell net gave neither (geometric A^2, self-change 15-170x).
Discrete-vs-continuum (Philip 12-19): the substrate version predicts a lone-wave self-change ~ (cell/lambda)^6 x the EH crossing
scale -- negligible for any real light unless cells are vastly larger than thought; a signpost direction, not a number.
Not yet: (E.B)^2 analogue (zero for this crossing geometry: parallel polarizations, 90 deg), polarization dependence (EH gives
distinct ratios for parallel vs perpendicular), counter-propagating packets (EH: maximal), where a (T-U)^2 rule's constants
c1/c2 would be read off.
Philip: cells have no size in meters (space is a product of cells) -> state the residual as a count: ratio ~ (6.4/N)^6, N = cells
per wavelength (equal to the crossing at N ~ 6, 1 % at ~14, 1e-6 at ~64). Only observed handle: light-by-light at LHC (lambda ~ proton
radius, QED to tens of %) -> N >~ 9 cells across a proton footprint; the coil pictures already need far more. No upper bound on N.
Exponent/constant belong to this staggered layout (other T/U placements could give 4 or 8).
Philip: light is a pattern/update ON cells, not carried by cell movement; the mechanism (gradients vs "self propulsion") is unknown.
-> correct reading of the crossing tests: ruled out a pattern carried by cell POSITIONS (geometric 3-wave mixing), not cells.
The bond/loop lattice is not the mechanism either; it fixes what any update rule must coarsen to: exactly quadratic at small
amplitude, no 3-wave term, even A^4 correction, lone pattern self-blind (T = U balance carried by the pattern itself).
Candidate test: a per-cell state update (no positions, neighbour differences only) checked for that coarse form; whether it
self-propels from its own two-part alternation or needs a background gradient to move.
Philip: "self propulsion" is nonsensical -> persistence = zero friction (lossless update; direction = carried state from
emission, nothing drives or stops it). Fragility: partial boundary contact can absorb/redirect/re-emit the WHOLE pattern.
Observed: detection is whole (one quantum or none); redirection can be partial (single-photon interference at a splitter).
A linear lattice takes overlap shares only -> whole absorption needs coherence at the exchange/receiver or period-wide
mediation. Candidate test: packet partly overlapping a finite-capacity threshold receiver (needs a period's worth): does a
triggered receiver drain the remainder, or does the rest pass on?

## Partial-overlap receiver (recv.py; linear bond/loop lattice, packet lambda 8, sigma 1 lambda unless noted, moving +x,
polarization z; receiver = resonant oscillator on 3 bonds along the polarization, antenna-type coupling: bond rate drives it,
its rate sources the bonds (positive energy, implicit step); internal damping gamma = what it keeps; runs/recv/*.log)
(first try coupled to the bond potential: unstable for kappa >= 1, potential unbounded -> discarded)
- kappa/gamma sweep: best taken share 2.8 % of the packet, cross-section 6 spacing^2 = 0.10 lambda^2 vs continuum resonant
  dipole limit 3 lambda^2/8 pi = 0.12: the lattice antenna draws in from beyond its own footprint, as a physical one does.
- offset 0 / .5 / 1 / 2 sigma: taken share 2.8 / 2.3 / 1.2 / 0.09 %, cross-section CONSTANT (6.1-6.4): it takes exactly its
  cross-section x the local fluence; no grabbing of the rest of the pattern.
- threshold (no keeping until it holds .1-1 % of the packet, then gamma .3 or 3): 2.9 / 2.9 / 2.9 % (gamma .3), 1.3-2.2 % (3):
  the threshold only delays; never more than the linear receiver.
- packet width sigma .35 / .5 / 1 / 2 lambda: 1.5 / 2.8 / 2.8 / 0.9 % (narrow packets spread before arriving); lambda 12: 1.8 %.
-> a LOCAL receiver, linear or threshold, cannot take the whole pattern: share = ~0.1 lambda^2 x local fluence, <= ~3 % here.
Observed (recalled, not checked here): single atoms also absorb with a ~lambda^2 resonant cross-section; tightly focused single-atom
extinction experiments reach ~10 %; detection is whole each time, and the rate of whole events matches the classical share.
Reading: the lattice share = the observed RATE; what it lacks is the whole/none outcome. If no ignorance/noise (only context),
that outcome must be set by something beyond a local receiver: the pattern holding together over a period (a disturbance at
one part redirects the whole), or the receiver's state/context (emitter = receiver) deciding. Next test candidate: a pattern
with a period-wide mediation term (nonlocal within the pattern) + the same receiver: does a partial take collapse to all/none?
Philip: Wheeler-Feynman / Landau damping / raw vacuum vs ionised ensemble?
- Wheeler-Feynman absorber theory: emission needs absorbers; radiation reaction supplied by their response (= emitter is
  receiver, vacuum not). Cramer transactional (1986): whole-quantum outcome decided per emitter-receiver pair (handshake), not by
  a local receiver -- matches recv.py (local receivers only take shares). In DST terms: two-ended exchange / canal, no time
  direction vocabulary. Observed: Purcell / inhibited emission (Gabrielse-Dehmelt 1985) -- fits modes or receivers; Partridge
  1973 open-sky null (recalled).
- Landau damping: resonance condition (receiver matches the pattern's phase speed) -> raw vacuum has no matching receiver =
  zero friction; transverse light in plasma has v_ph > c, not Landau damped; Cherenkov = inverse. Plasma echo (Malmberg 1968):
  damped state persists in the ensemble = redistribution, not loss. Ionised ensemble = collective receiver: cutoff reflection
  (whole-wave redirection), index < 1.
Candidate tests: (a) ensemble of spread-resonance receivers + second pulse (echo); (b) two-ended exchange: emitter + two
receivers, transfer completes only when a receiver's response returns -> does the whole go to one?

## (a) Receiver-ensemble echo (echo.py + echocomb.py; runs/echo/*.npz)
Sheet of 64 receivers (one bond each, resonances spread +/-10 %, coupling .1) in a long periodic channel (400 x 8 x 8, absorbing
ends); plane packet 1 then packet 2 (2x amplitude) 120 behind. Pulse-made response = full run - each pulse alone.
- linear receivers: pulse-made response 1e-16 (none): a linear ensemble cannot echo.
- anharmonic (Duffing beta 1): after pulse 1 the coherent sheet response decays ~10x (phase spread); after pulse 2 a coherent
  burst returns at t 303 (predicted 299), peak 5.9e-2 = 1.1x the pulse-1 response, falling to 1.1e-2 after. beta 10/100: mixing
  without a clean echo; with coupling .5 + 5 % spread: no clean echo (collective radiative coupling of the sheet dominates).
-> the "lost" coherent response is redistributed into receiver phases and recalled by a second pulse: decay = redistribution
in the ensemble, not loss (plasma/photon-echo analogue). Needs nonlinear receivers.

## (b) Emitter + two receivers (exch.py; runs/exch/*.log)
Emitter oscillator (starts moving) + two keeping receivers 4 spacings either side, across the polarization. Open box: 99 % goes
outward, ~2-3 % per receiver (cross-section share). Closed box m 32 (complete absorber, Wheeler-Feynman condition): receivers
keep ~30 % each by T 4000, rest still in the field. Asymmetry = receiver detunings 0.3(1 -/+ eps).
R1 share of what was kept (kap .5, gam .05, T 8000):
eps     | linear detuned | self-tuning (resonance tunes in as it keeps; ks .1) | (ks .3)
+0.3    | 0.744          | 0.906                                              | 0.769
+0.1    |   -            | 0.659                                              | 0.596
-> a "the more it has kept, the better it takes" receiver AMPLIFIES a small context difference (74 -> 91 %) but does not give
all-or-none; when the tuning saturates early both end equal. Winner-take-all from a shared pool needs reinforcement faster than
proportional AND the winner draining the pool before the other tunes in; in a local field a receiver's take rate is capped at its
~lambda^2 cross-section, which limits both. Caveats: runs incomplete (67-80 % still in the field at T 8000), energy accounting
offset ~-9 % at kap .5 (same in all variants), tuning rule imposed (parametric).
Reading: local receivers in a linear field give rates (shares), echoes (redistribution) and amplified preference, not whole
outcomes; whole-or-none still points to something that holds the pattern together (period-wide mediation) or a two-ended
canal, not to receiver dynamics alone.

## Floats vs counts (fp32check.py, intlat.py; runs/int/)
Float precision: lambda 8 crossing in float64 vs float32: g 1 share 1.6163e-4 both (5 digits); g 0 floor 2e-30 -> 7e-13.
Today's results sit far above rounding floors (the "zero" controls ARE the floors).
Integer-count lattice: A' = 2A - A_prev - round(L A / 4), sign-symmetric rounding (dt^2 = 1/4): exactly invertible (every run
stepped back to its exact start). m 64, lambda 8, peak counts N:
N        | crossing-made | lone self-change | lone vs float lattice | energy drift
3        | 151           | 177              | 133                   | +131
30       | 9.9           | 9.4              | 7.8                   | +6.9
100      | 1.35          | 1.25             | 1.15                  | +0.89
1000     | 2.3e-2        | 2.2e-2           | 2.3e-2                | +1.2e-2
1e4      | 3.6e-4        | 3.3e-4           | 3.8e-4                | -4e-5
1e6      | 8.5e-8        | 7.2e-8           | 8.1e-8                | -4e-6
-> rounding changes a LONE pattern as much as a crossing (all three columns equal): per-pattern, deterministic, ~ (100/N)^1.8.
It is not an interaction and fails single-wave blindness; below ~100 counts the pattern is not a wave at all (dead zone: force
below one count is dropped, tails creep, measured energy grows). A naive integer rule needs counts >> 1e3 per pattern to look
like the float lattice. Exactly linear integer schemes are blocked in this form (Courant needs dt^2 < 1/3 -> division).
Candidate: carry the remainder per bond as sub-count state (error feedback): integer, reversible, rounding error stays bounded
instead of accumulating -> test whether lone patterns then stay intact at low counts.
Remainder carried per bond (floor + carry, integer, exactly invertible -- verified): WORSE at low counts (3: 1.8e3, 100: 4.9,
1000: 5.8e-2, 1e6: 1.0e-7) and the deviation from the float lattice EQUALS the energy growth: the carried force arrives late,
a lagging restoring force pumps the oscillation (anti-damping). Plain rounding also pumps (dead zone).
-> neither integer rule conserves anything exactly; at low counts both add energy, per pattern, not by interaction. An integer
wave rule faithful at few counts needs an EXACT integer invariant (e.g. conserved tokens moving between cells, lattice-gas
style), so that energy is a count by construction. Receiver test on integers: not run (the field rule itself fails first).

## Token lattice (tokens.py, tokwave.py; runs/tok/)
Whole tokens on 6 links per site; step = local exchange (head-on pairs with no singles turn to the next axis: x->y->z->x;
count and push kept; a permutation of the 64 site states) then every token hops one site. Exactly reversible (background run
stepped back to its exact start), token count and x-push conserved exactly (565/565 etc. at every mark).
Pulse = extra +x tokens in a slab of 8 planes; difference to the background-alone run, smoothed over 8 planes, 8 arrangements:
background/site | pulse/site in slab | speed (steps 60/120/180)  | peak per plane 60 -> 180 | within +/-20 planes at 180
0.6             | 0.90               | .77 / .73 / .73           | 364 -> 184               | 0.77
1.8             | 0.21               | .58 / .58 / .62           | 110 -> 71                | 1.09
1.8             | 0.70               | .62 / .60 / .61           | 352 -> 216               | 1.12
3.0             | 0.50               | .58 / .56 / .58           | 269 -> 162               | 1.16
-> a compression pattern forms and travels at the rule's own speed 1/sqrt(3) = .577 (dense background; sparse background ->
tokens near ballistic, faster); speed independent of pulse size, peak ~ proportional (linear regime on average). The slab also
sends a rarefaction (token deficit) the other way (recoil). The pattern spreads and its peak falls ~40 % over 120 steps
(collisional damping/dispersion): sound-like, longitudinal, NOT lossless. One arrangement alone already shows the wave (peak equal to
the average), but one extra token reroutes collisions everywhere (difference field fills the box at speed 1): the background
arrangement is context the pattern is entangled with. Wave needs a background (no tokens -> ballistic tokens, no wave): matches
"base layer never empty".
Open: lossless propagation (damping is from collisions: rule-specific?), a transverse (light-like) pattern needs tokens with an
orientation/twist state, whole-token receiver test.

## Ordered (Saha-limit) token backgrounds (tokorder.py; runs/tok/order_*.log; single deterministic runs, all exactly reversible)
background (tokens/site)       | pulse                 | speed 30/60/120/180      | leading peak height (launch = 1)
pair +-y every site (2)        | full slab, 1/site     | .43/.52/.49/.51          | 1.12 constant to the token (1152 each mark)
checkerboard pair (1)          | full slab             | .43/.52/.49/.51          | 0.56 constant (576)
two pairs every site (4)       | full slab             | .23/.28/.31/.32          | 1.50 constant (1536)
pair (2)                       | every 3rd line (.33)  | .53/.60/.54/.56          | 1.13 -> 0.86 -> 0.61 -> 0.50
3-site pattern, not stationary | full slab             | .60/.62/.63/.61          | 0.74 -> 0.58 -> 0.43 -> 0.46
-> ordered, stationary background + transversely uniform pulse: the leading front does NOT damp (height constant to the token
over 180 steps; random background lost ~40 %). Disorder is what damped the earlier pulses.
-> speed set by the fill: 2/site ~.51, 4/site ~.32 (denser = slower; a medium/refraction analogue from the background alone).
-> but it sheds a wake: sites differing from background grow (12 % -> 59 % for pair), +/- debris behind the front; and a
pulse with transverse structure (every 3rd line) DOES decay (0.50 by 180) even on the ordered background.
Caveat: a transversely uniform pulse on a uniform background is effectively a single-line problem (lattice-locked front), so the
no-damping is partly geometry. Real light has transverse structure -> next: wide smooth transverse envelope; and the source-spacing
family (background set by token sources at spacing d, d -> large = these ordered limits).
Philip: "damping" is just another form of equilibrium/offloading. -> tokens and push are conserved and every run is reversible:
the falling peak is the pulse OFFLOADING into the background (random: many channels; ordered + uniform front: none at the front,
the wake is the offload; ordered + structured: transverse channels). Light in the void = a pattern with no offload channel into
the ordered fill (Landau-type: no receiver matches it). Next runs report offload (where extra tokens/push go, how fast).

## Persistence: steady pulse train (tokstream.py; runs/tok/stream64_*.log; Lx 2560, 64 pulses every 24 steps)
Philip: single photons are not the general case; light arrives over long spans, so the path is usually already in equilibrium
with it (save sporadic active context such as ionised plasma). Measure: excess tokens at x 60/180/360, amplitude at the pulse
rate per quarter of the train (floor = median other-rate level ~3-5 in all runs).
background / pulse      | x 360 rate amplitude, quarters 1-4 | per pulse injected
random / slab           | 35 20 9 11  (x 60: 38 44 47 49)    | ~2860
random / disc r 10      | 31 32 16 9                         | ~730
ordered pair / slab     | 498 480 192 913                    | ~2750
ordered pair / disc     | 19 30 13 56                        | ~700
-> no sign that the random path becomes transparent as the train goes on: far-plane modulation FALLS (35 -> 11) while near-plane
modulation rises; the stream deposits a steady excess along the path (mean excess ~1050 per window in random/slab) = the path
takes the content as raised fill, and more fill offloads more. Ordered + slab keeps a strong modulation (~20-30 % of the
injected per-pulse count) at all distances, fluctuating; ordered + disc is weak (transverse offload) and fluctuating.
Flaws: the "emitter" PUMPS tokens (net flow), while light carries no net token flow -> the path fills up; a zero-mean emitter
(oscillation of push, no net tokens) is the right source. 64 pulses is far from "thousands of years"; the transverse box (32)
is periodic, so the disc sees its own images; one collision rule only.
Zero-net-flow emitter ("piston": in the slab, tokens turned to +x for half a cycle, to -x the other half; token count kept;
runs/tok/piston_*.log). x 360 rate amplitude, quarters 1-4 (floor ~2-3):
random / slab 42 19 6 15; random / disc 27 29 5 9; ordered / slab 871 973 411 756; ordered / disc 11 12 7 13.
-> same picture as the pump: on the random background the far signal FALLS over the train (the path gets more disturbed, not
settled); ordered + slab carries strongly throughout; ordered + disc weak but steady.
Structural point: in a reversible, conserving rule the path can only settle into a state that passes the stream if the
disorder it holds is exported somewhere. Here the transverse box is periodic (32) and closed: offloaded agitation cannot
leave, so it accumulates on the path. Real void paths are open sideways (and have receivers). Next test: wide transverse box with
an escape region at the sides (tokens leaving are replaced by ordered fill = the far context), then the train again.
Philip: the process is not actually reversible -- reversibility presumes no cost. -> exact invertibility was a lattice-gas
convention, not physics. Consequence: a one-to-one rule can never settle by itself (only export disorder); a costly (many-to-one)
rule keeps count/push but has preferred states it relaxes toward, so a path can settle into equilibrium with a persistent stream
without an exit. Candidate rule: at each site pick, among states with the same count and push, the one best matching the
neighbours (fixed tie-break); the prior arrangement is not recoverable (the cost). Tests: random background relaxes?; pulse;
persistence train.

## Costly (many-to-one) token rule (costly.py; runs/tok/costly_relax_p0.3.log, cost*_*.log)
Rule: per site, among arrangements with the same count and push, pick the one best matching the neighbours' occupied links
(keep current on ties), then hop. Count exact; not invertible.
Relaxation from random (fill .3, 48^3): sites rearranged per step .090 -> .0002 (400 steps); identical neighbour sites .04 -> .26;
x-axis pairs come to dominate. -> it settles by itself, as expected for a costly rule.
Piston train (64 cycles), x 360 rate amplitude quarters 1-4: random start slab 701 657 638 158; settled 400 slab 687 649 614 167;
random start disc 213 216 202 45; settled disc 217 186 190 66 (floor ~2; x 60 equal to x 360). [reversible rule random: 42 19 6 15]
BUT the signal moves at speed 1.0 (lag x60 -> x360 = 300 steps; reversible rule .63): it is FREE FLIGHT of the turned tokens.
Singles have no alternative arrangement (one-member class) so never exchange; pairs only realign. The costly rule as built
removed most exchange: no offload because almost nothing interacts, and settling makes no difference (settled = unsettled).
(Quarter-4 drop = window passes the end of the train, lag assumed .55.)
-> not yet a test of "path settles with the stream". Needs a costly rule that still exchanges push (collision-like 2-for-2
turning, choice by neighbours/cost), so the signal is collective (speed < 1) and offload exists to be settled.

## Costly rule variants (costly.py --force 0/1/2; runs/tok/{x,t}cost*)
Relaxation from random: keep-on-ties .090 -> .0002 rearranged/step (settles); forced exchange (must take an alternative,
direction by neighbours) .19 constant, no order growth (never settles, gas-like); change-on-ties .12 -> .0008 (settles,
identical neighbours .04 -> .33). -> in these rules, settling = exchange stops.
Piston train, rate amplitude x 60 | x 360 per quarter, signal speed (lag x60 -> x360):
forced exchange, random    | 180 164 166 158 | 35 20 25 23 | speed .54 (collective), ~85 % offloaded in transit, steady over the train
change-on-ties, random     | 201 47 36 28    | 42 25 22 5  | speed 1.0 (free flight), x360/x60 rms 1.3 (no transit offload)
change-on-ties, settled 400| 58 45 29 28     | 32 21 20 7  | speed 1.0, rms 1.25
keep-on-ties (earlier)     | ~620            | ~650        | speed 1.0
-> two regimes: an exchanging (unsettled) background carries a collective pattern below max speed and takes most of it on the
way (steady share, no worsening, unlike the reversible rule); a settled background stops exchanging, so whatever leaves the
source crosses at max speed with nothing taken in transit (void-like), but with change-on-ties the drive's coupling at the
source FALLS over the train (near signal 201 -> 28): the emitter's own neighbourhood settles against the drive.
Not seen: a path that settles WITH the stream so a collective pattern passes better over time. In these rules settled means
no exchange at all, so the carried thing in a settled path is free-flying tokens, not a pattern on the background.
Open: a rule whose settled state still exchanges (an ordered but active background, like the 'pair' cycle x->y->z), with cost.

## Saha-limit family (saha.py; runs/saha/d*.log, running)
Philip: start with the Saha limit -- no charge carriers, no offload path -> a pattern must cross with zero loss, infinitely.
Background = costly keep-on-ties rule settled 600 steps; carriers = fixed sites that keep exchanging (forced choice) on a
cubic grid at spacing d (0 = none, 64, 32, 16, 8); single piston pulse; track the pulse's extra push inside the front window.
Philip: "we should recover the displacement current here in the macro." -> In the carrier-free limit the coarse equations must
hold the displacement-current term (two coupled quantities regenerating each other at fixed speed, no carriers); carriers add
a conduction term (offload) ~ carrier density. Status: ehlat bond/loop lattice (g 0) HAS it exactly (discrete Maxwell form).
Token rules do NOT: settled costly = free flight (one quantity, advection), reversible gas = sound (pressure/density pair,
longitudinal, offloads). Needed: tokens with two coupled state kinds (e.g. link occupancy + face circulation) whose coarse limit
is "one changes by the circulation of the other"; test: transverse disturbance, coarse rates obey the coupled relation, zero
loss at d -> inf. Conduction side checkable now: loss per distance ~ 1/d^3?
Result (2048 x 32 x 32, fill .3, settled 600; push in front window +/-16 about x0 + step, of the pulse's extra push):
d (carriers, share of sites) | step 50 | 200  | 700  | 1500 | sites differing from no-pulse run at 1500
none                         | .666    | .702 | .762 | .770 | 463826 (23 %)
64 -> NO carriers placed (transverse box 32 < 64; identical to none)
32 (64, 3e-5)                | .680    | .719 | .783 | .815 | 482850
16 (512, 2.4e-4)             | .648    | .684 | .727 | .747 | 511939
8 (4096, 2e-3)               | .697    | .724 | .752 | .742 | 618999
-> no carriers: after launch the front keeps its push over 1500 steps (no decline; slight rise) = zero transit loss within
resolution, as the Saha limit requires. But ~1/3 of the push leaves the front at launch (the drive kicks the settled
arrangement), and the pulse leaves a growing trail of rearranged sites (23 % of the box) without carrying push away: the
background arrangement is changed (unsettled) by the passage even though nothing is taken.
-> carriers as built make no measurable difference up to d 8: forced choice only acts on multi-member site states, lone tokens
pass untouched -> a weak stand-in, no conduction term to scale. Real carrier = a site that takes any token's push (recoil,
re-emission), then loss vs 1/d^3. And this zero loss is free flight (one quantity), not the displacement-current pair.

## Two-state integer pair (pairauto.py)
Integer bond counts v and loop counts B, per axis in turn: v -= circulation of B along that axis, B += circulation of v (unit
steps): exactly integer and linear, the carrier-free coupled pair by construction. Result: UNSTABLE, energy x1e24 within 12
steps for every direction (unit steps exceed the 3-direction stability bound; splitting does not rescue it).
General constraint (math, not a run): a linear map on integer counts that keeps a quadratic sum exactly is a signed permutation
(the only orthogonal integer matrices); one that keeps a plain count with non-negative entries is a permutation. So an exactly
lossless, linear, integer rule can only MOVE and TURN (and flip sign of) counts: a single count never splits. Fractional
splitting (diffraction of one pattern into many paths) needs either many counts (patterns made of many, each going one way,
the way decided by the local state = context) or a nonlinearity (rounding, which we saw changes lone patterns).
Reading (speculative): whole-or-none could be this -- a count never splits; interference/diffraction is many counts each taking
one path set by context. This is the token picture again; the displacement-current pair then has to be a coarse property of
how many counts turn (circulation) and move, not a per-site linear update.
Real carriers (turn every token on the site one step along +x,+y,+z,-x,-y,-z; push change taken by the carrier;
runs/saha/scat_d*.log). Pulse push still in tokens at step 1500 (of start) | front share 50 -> 1500:
d 32 (3e-5): 2797/2804 (-0.3 %) | .67 -> .80;  d 16 (2.4e-4): 2819/2863 (-1.5 %) | .64 -> .72;
d 8 (2e-3): 2619/2800 (-6.5 %) | .67 -> .85;   d 4 (1.6e-2): 2539/2834 (-10 %) | .59 -> .63
-> the carriers do take push, more with density (d >= 16 indistinguishable from none), but NOT ~1/d^3 (d4/d8 = 1.6, not 8) and
the totals wander up and down between marks (d 8: 2701 at 700, 2805 at 1000): the pulse-minus-background difference is chaotic
(one extra token reroutes background tokens through the carriers differently), so the conduction scaling is not measurable
cleanly with single runs. Needs averaging over arrangements, or carriers that keep a tally of absorbed push directly.
Averaged (4 arrangements each; Lx 1536, 1000 steps; runs/saha/avg_d*_s*.log), pulse push lost, steps 100 / 400 / 1000:
d 4 (1.6e-2): .042 / .041 / .041 (+-.004-.043);  d 8 (2e-3): .002 / .012 / .016;  d 16 (2.4e-4): .001 / .000 / .007
-> loss does NOT grow with distance: a one-time share taken early, then flat (no conduction-type steady loss). The early share
scales ~1/d^2 (d4/d8 ~ 3.5-4, d8/d16 ~ 2-4), i.e. the fraction of x-LINES that hold a carrier: carriers sit on an x-aligned grid
and the pulse is free flight along lines, so each carrier line is emptied by its first carrier and later carriers on the same
line find nothing (shadowing); lines without carriers never meet one. Geometry artefact of an aligned grid + free flight.
Expected with randomly placed carriers: Beer-Lambert attenuation, loss per distance ~ carrier density (1/d^3). Not yet run.

## Lowest hydrogen line / void cutoff (discussion)
Series after Pfund: Humphreys (n 6), then unnamed; adjacent-level jump n+1 -> n ~ 27.2 eV / n^3 -> no floor in principle;
observed radio recombination lines (H109a ~5 GHz; carbon n ~ several hundred at LOFAR), lab Rydberg n ~ hundreds; practical
floor set by context (Inglis-Teller: neighbours/fields destroy high n).
Philip: a raw void has a FINITE cutoff, not the infinite limit -- likely where two protons stop knowing about each other.
Estimate (orbit radius n^2 a0 = half the neighbour spacing d): nu_floor = sqrt(2/pi) f_plasma = 0.80 f_plasma exactly
(orbit (2 pi nu)^2 = e^2/(4 pi eps0 m r^3), r = d/2, n = d^-3); 7.2 sqrt(n) Hz vs 9.0 sqrt(n) Hz (n per m^3). Mean IGM ~0.2/m^3
(inferred, cosmology/G-dependent): d ~1.7 m, n_max ~1.3e5, last jump ~1.3e-14 eV ~3 Hz; voids ~1-2 Hz. -> the lowest emission line
and the lowest frequency the medium carries (plasma cutoff, observed: ionosphere, pulsar/FRB dispersion) are the same
Wigner-Seitz cell. If the reach R < d/2 the cutoff follows R instead (n_max^2 ~ R/a0) and the match to sqrt(density) breaks:
testable in principle, not with present data.
Philip: electron-electron interactions emit too (differs from hydrogen); a diamond can also form by congestion and redirection.
-> e-e: no dipole (same charge/mass ratio: charge centre = mass centre), only the shape (quadrupole ~ (v/c)^2) channel =
redirection of the congested flow between them; e-ion: dipole (mismatch); bound H: lines. Context-made emission without partner
asymmetry (observed): Cherenkov (congestion: faster than the medium carries), transition radiation (redirection at a boundary,
no acceleration); Mach diamonds (flow vs ambient). 12-19 column chain = this kind (edge between contexts). So e-e emission is
weak when isolated, grows with crowding (dense plasma, boundaries, speeds near what the medium carries).

## Finite-capacity carriers (carriers.py; runs/saha/cap_*.log; random sites, 3 arrangements each, accounting closes to 1.0000)
Philip: carriers don't have infinite capacity -> rejection / re-emission. Rule: carrier store (push) capacity C; below C it
captures (turns tokens one step along the direction cycle); at C it releases or rejects, whichever lowers its store.
Pulse push shares at steps 50 / 200 / 1000: front | in tokens elsewhere (redirected/re-emitted) | held by carriers
d 4, C unlimited: .39 .02 .06 | .04 .13 .18 | .57 .85 .76   front decay length ~134 steps
d 4, C 2:         .78 .33 .00 | .17 .59 .90 | .05 .08 .10   front decay length ~194, but ~90 % RE-EMITTED, held <= 10 %
d 8, C unlimited: .74 .61 .07 | .16 .00 .10 | .10 .39 .83   decay length ~379 (steady, Beer-Lambert-like; d4/d8 2.8, not 8)
d 8, C 2:         .62 .64 .67 | .37 .36 .32 | .01 .01 .01   NO decay after launch: transparent
-> unlimited carriers = a true sink: steady attenuation, push ends held. Finite carriers settle WITH the background (stores fill
during the 600 settle steps), then mostly reject: at d 8 the pulse crosses 1000 steps with no further loss (only the launch
share redirected); at d 4 they still redirect the front, but re-emit it (90 % stays in tokens), holding almost nothing.
This is Philip's persistence picture in miniature: a medium in equilibrium (carriers full) passes the pattern; what remains
is rejection / re-emission (redirection), growing with carrier density, not absorption.

## Coupled-pair token rule, first version (pairtok.py; runs/tok/pairtok_*.log)
Tokens on links + integer circulation per face. Each step: face circulation -= circulation of token push around it; each site
re-picks its arrangement (same count) toward the push change demanded by the surrounding circulation (ties keep = cost); hop.
- random background: circulation runs away (mean |C| 400 after 100 steps: the background's own push loops feed it); with a cap
  (+-2) it saturates; the launched band dissolves into a spreading chaotic difference (hop) or freezes (no hop). No pattern.
- ordered pair background (push 0, C 0), launch +2 band (cap 2 or 8): the band splits into two FRONTS moving out at 0.5/step
  (two-pair background, no hop: ~1/step), circulation and y-push moving together (exchange alone, no free flight needed).
  But each front SWITCHES the medium: behind it C sits at the cap and push at +-1 for good (|C| difference grows 24k -> 65k);
  a switching/domino front, not a passing wave; nothing restores.
- launch +1 (or narrow): frozen -- below threshold (a +-y pair cannot realise a unit push change; ties keep).
-> the coupled pair DOES carry itself through the carrier-free ordered medium at a fixed speed set by the rule, via exchange only
(the displacement-current form "in a sense"), but as a thresholded switching front. Missing: restoration behind the front (the
medium returning so the pattern is a passing cycle, not a one-way switch) -- e.g. circulation consumed by the turns it causes
(debit), which the sketch had and this version left out.
Debit / leapfrog order (push re-picked from circulation first, circulation then changed by the circulation of the NEW push;
runs/tok/pairtok_*lf*.log): no restoration either. Fronts still move out (0.5/step pair, ~1/step two-pair), push behind them
stays at +-1 per site, and where the two oppositely-signed push regions meet (band centre) their circulation is constant, so the
face circulation there RAMPS without bound (uncapped: 61k at step 120) or sits at the cap.
Root cause: per-site push can only change by whole units and saturates at +-1 for these fills -> the linear range is ~1 count,
so the pair behaves as a switch (threshold + hysteresis), never as a restoring cycle. Same lesson as the integer-count lattice:
a wave (restoring, passing) needs MANY counts per coarse cell; with few counts the coupled pair is a domino front.
Options: (a) links holding many tokens (counts 0..Q) so push has a wide range per site; (b) coarse-grain: let the coupled
relation hold between block sums over many sites (the macro), with each site still a switch.

## Coupled pair with many tokens per link (pairq.py; runs/tok/pairq_*.log) -- displacement current "in a sense" recovered
Philip: if we need to go bigger we can. Each link holds many tokens (background 1e5 per link, push 0); exchange only (no hop):
the surrounding circulation demands a push change, the site moves whole tokens between its opposite links (push +-2 per token,
count kept), then face circulation changes by the circulation of the new push; both by 1/2 (half-steps, within the stability
bound). Launch: circulation band (Gaussian, width 8, peak K counts), uniform across. Integer rule vs the same rule unrounded.
K      | pulse peaks (step 100 / 600) | speed | left at launch site | energy at 600 (unrounded 1.0005) | integer vs unrounded
30     | 12 / 12                      | .495  | 2-6 counts          | 1.20                             | .70
100    | 52 / 52                      | .502  | 4-17                | 1.15                             | .52
1000   | 509 / 509                    | .502  | 6-13                | 1.0038                           | .064
10000  | 5000 / 5000                  | .500  | 5-16                | 1.0006                           | .024
-> the band splits into two passing pulses of exactly half height (the coupled-pair split), moving at a fixed .5 sites/step
(= the half-step rate), the medium RESTORES behind them (launch site back to a few counts of debris), no loss over 300 sites,
token count exact, no clamping. It is carried by exchange only (no token travels): a pattern/update on cells. The rounding debris
floor is ~10 counts regardless of K, so it is clean for K >> 10 and noisy (energy creeps +15-20 %) at K ~ 30-100.
-> with enough counts per cell, whole tokens + integer circulation give the carrier-free coupled pair: restoring, lossless,
fixed speed. Next: transverse structure (3D packet, isotropy), carriers (finite capacity) in this model for the conduction term,
crossing packets (should be linear up to rounding).

## Many-token coupled pair: direction, crossing, conduction (pairq3.py, cond.py; runs/tok/pq_*.log, cond_*.log)
- Direction (periodic box 96, band width 4 along the direction, mean-distance speed before wrap contamination, steps 10-30):
  x 0.500, xy 0.505, xyz 0.50 sites/step -> same speed along axis, face and body diagonals at long wavelength (~1 %).
  Wider bands / later steps are contaminated by the periodic copies meeting (diagonal period is m/sqrt2, m/sqrt3).
- Crossing (two bands, across x and across y, run(A+B) - run(A) - run(B)): scattered share 8.5e-2 / 9.4e-3 / 9.4e-4 / 1.7e-4
  at K 300 / 1000 / 3000 / 10000 = constant ~20-count rounding debris (share ~ K^-2). The rule is linear apart from rounding:
  patterns pass through each other; the only "interaction" is rounding, as in the integer lattice.
- Conduction (random carrier sites move push into a store at rate sigma per step; coherent pulse amplitude / no-carrier):
  unlimited store, d 4, sigma .1: .63 at 600 steps vs uniform Ohmic prediction exp(-f sigma t/2) .62 -> matches.
  strong sigma 1 (each carrier zeroes its push): .89 (pred .008) -> a strong carrier pins its site and scatters, it does not
  absorb (perfect-conductor/mirror limit); absorption peaks at intermediate sigma.
  finite store (rejects further intake when full, gives back when the field reverses): cap 300 ~ unlimited; cap 50 d 4
  sigma .1: .86; cap 10: >= .97 for sigma >= .1 -> saturated carriers are transparent (same as the single-token carriers).
  small-sigma residual (~10 % at d 8 even sigma .03) is conversion of the coherent pattern into incoherent debris by point
  scatterers + the rounding threshold (sigma*push < 1 does nothing).

## Resolution doubling (resol.py; runs/tok/resol.log) -- Philip: how much more accurate per doubling, iteratively
Same pulse (Gaussian width w sites) travels 20 widths; error = rms(pattern - exact continuum split)/rms, after a fitted constant
position offset. Doubling resolution = doubling w and steps.
w        4       8       16      32      64      128
unround  3.4e-2  8.5e-3  2.1e-3  5.3e-4  1.3e-4  3.3e-5   x4.00 per doubling exactly (second order)
K 1e7    3.4e-2  8.5e-3  2.1e-3  5.5e-4  1.1e-4  1.2e-4   follows x4 to w 64, then rounding floor
K 1e5    3.4e-2  9.0e-3  1.1e-3  1.6e-3  2.8e-3  6.8e-3   best at w 16, then worse
K 1e3    2.5e-2  2.8e-2  4.6e-2  8.0e-2  1.1e-1  1.4e-1   floor from the start, grows with steps
- offset: a fixed ~0.24-site shift (push on links vs circulation on faces, half-site stagger) -> relative to the pulse it halves
  per doubling. In the integer runs rounding ADDS a drift (offset .55 at K 1e5 w 64, >1 site at K 1e3): rounding acts as a small
  speed error that accumulates with steps.
- rounding floor moves out ~x4 in resolution per x100 counts (K 1e5 -> best w 16, K 1e7 -> best w 64): to keep gaining x4 per
  doubling, counts per cell must grow ~x10 per doubling (~resolution^3.3). Refinement without more counts makes it WORSE
  (more steps, more rounding).
Philip: lattice geometry is open; we want relationships that allow observations, premise = no singularities because of a
discrete floor. Sorting today's results by that:
- geometry-independent: lossless linear integer rule = permutation (a count never splits); a restoring wave needs many counts per
  coarse cell; whole-count rounding sets an accuracy floor and an optimum scale (finer than that is worse); rounding = small
  speed drift growing with distance; saturated carriers are transparent; strong carriers scatter rather than absorb.
- stencil-specific (cubic, staggered): second order x4 per doubling, the 0.24-site offset, the resolution^3.3 counts exponent,
  speed 0.5/step, ~1 % isotropy.

## Rounding drift, lattice-free estimate (Philip: approximate the drift outside any lattice first)
A pattern spans w cells across its width and holds up to K counts per cell; it advances ~1 cell per update. Each update discards
a remainder <= 1/2 count per cell. Moving a smooth profile by delta cells changes a cell by ~delta*K/w counts, so a 1/2-count
error is equivalent to a position error of ~w/(2K) cells.
- systematic rounding (bias does not cancel): every update adds the same sign -> speed bias dv/v ~ c_b * w / K (c_b = bias
  fraction). Drift grows linearly with distance.
- unbiased rounding (cancels like a walk): position error ~ (w/K) * sqrt(updates / w) -> grows as sqrt(distance), dv/v -> 0.
Calibration from today's lattice runs (systematic, half-away rounding): K 1e5, w 64: 1.2e-4 cells/update -> c_b ~ 0.2;
K 1e3, w 4: 1.7e-3 -> c_b ~ 0.4. So c_b ~ 0.2-0.4 for a plain rounding rule.
Observation (tier: inferred -- distance from redshift + cosmology, no G): GRB 090510 photons from keV to 31 GeV arrived within
<~1 s after ~2e17 s of travel -> differential |dv/v| <~ 1e-17 across a ~3e6 range of wavelength.
-> if the rounding is systematic and K does not scale with wavelength: K/w >~ 1e16 for the keV light, i.e. with w = lambda/ell
   (ell = floor cell): K * ell >~ 1e16 * lambda. Example only: ell = Planck length, 10 keV (lambda 1.2e-10 m) -> w ~ 8e24,
   K >~ 1e41 counts per cell. Any ell: count depth must exceed ~1e16 x the cells across a wavelength.
-> if the rule's rounding is unbiased (remainders cancel), no speed bias; the walk gives a random arrival spread
   ~ (lambda/K) * sqrt(N_wavelengths * w) -- far weaker constraint.
The relationship to carry forward (geometry-free): systematic remainder handling turns the discrete floor into a
wavelength-dependent speed (dispersion ~ w/K); observed dispersionless arrival over cosmological paths demands either an
enormous count depth or remainder handling that cancels.

## Single-token carrier density x capacity scan (carriers.py; runs/saha/scan_*.log, 2 arrangements each)
front share at step 100 / 400 / 1000 (held at 1000):
d4: cap1 .79/.67/.35 (0)  cap2 .61/.11/-.04 (.10)  cap4 .50/.06/.06 (.10)
d5: cap1 .66/.64/.66 (0)  cap2 .77/.32/.03 (.05)  cap4 .63/.14/.03 (.06)
d6: cap1 .58/.54/.14 (0)  cap2 .76/.68/.23 (.06)  cap4 .85/.45/.08 (.09)
d8: cap1 .61/.64/.38 (0)  cap2 .64/.69/.74 (.01)  cap4 .67/.74/.79 (0)
-> sparse (d8) with cap 2-4 stays transparent; dense carriers redirect the front out (re-emission, held <= .10); cap 1 is
erratic (2 arrangements not enough). Trend only; the many-token model (cond.py) gives the cleaner version of the same result.

## Turns, not wavelengths (helix.py; runs/tok/helix_*.log)
Philip: light as number of turns in a window; the last period at absorption need not be a full cycle (it is an interaction).
Circularly polarised one-way packet in the many-token pair (push vector turns once per 32 sites, envelope sigma 48 ~ 9 turns
above 2 % amplitude). Turn density = helicity/energy of the plane-averaged push (1.00 = launch helix, sign = hand); time-turns =
turns the push vector makes at a fixed probe, or the slab carriers' store vector makes (fractional allowed).
- free, K 1000: turn density 1.004 -> 0.996 over 650 sites, energy .989; probe counts 8.75 time-turns as the packet passes.
  Hand -1 is the exact mirror. Turn density holds to <1 %.
- low count depth: K 30 / 10 / 3: energy x5 / x38 / x300 by step 1600 and turn density .21 / .05 / ~0: rounding CREATES energy
  (debris) and scrambles the turns; the circular pattern needs >> 30 counts. (Plain rounding is not energy-safe at low depth.)
- absorbing slab (carriers, unlimited store): sigma .05 (40 sites): absorbs ~96 %, store turned 7.50; sigma .3: reflects 25 %,
  absorbs ~75 %, store turned 9.03; thin (4 sites) sigma .3: absorbs ~59 %, reflects 29 %, transmits 12 %, store turned 7.25.
  -> the absorber's turn count is fractional (7.25, 7.50, 9.03), set by how long it is exposed to appreciable amplitude, NOT by the
  absorbed share (59 % and 96 % both ~7-7.5 turns). It ends at whatever angle the packet leaves it: a partial final turn, kept.
  Reflected light comes back with the spatial winding reversed (density -0.78 to -0.98), same time-sense at the probe.
- note: a packet's turn count is not an integer (envelope); the integer-like quantity is turns per wavelength (density 1).

## Remainder handling (remain.py; runs/tok/remain*.log)
Circular packet, many-token pair, vs the same rule unrounded. Modes: away (half away from zero, used so far), even (ties to even,
stateless), floor (always down), carry (each site keeps its remainder: 2 residue states for push (/4) and 1 for circulation (/2),
added next step).
K 10000, lag (sites behind the unrounded pattern) at 800 / 1600 / 3200 / 6400 steps:
  away  -0.16 -0.64 -1.71 -1.95   err .041 .069 .136 .227
  even  -0.15 -0.48 -1.22 -0.60   err .011 .035 .092 .121
  carry -0.00 -0.01 +0.03 +0.58   err .004 .007 .014 .023
K 1000 at 1600: away lag -4.8 err .36 | even -2.9 .16 | carry +0.06 .063 (turn density 1.000)
floor: energy x39 even at K 1000 (bias = pump).
Low depth (K 3-30): every mode creates energy (x3-x300) and scrambles turns; even at K 3 freezes (all increments round to 0).
-> carry removes the systematic speed drift (sub-site over 3200 steps) and cuts shape error ~10x vs away; shape error still
grows ~linearly with distance (~n^0.85), so it is coherent, not a walk. It does NOT remove the low-depth breakdown: the pattern
needs >~ 100-300 counts per cell whatever the remainder rule.
-> for the observation constraint (dv/v <~ 1e-17): with residue carry the speed bias is gone at this precision, so the bound
moves from "count depth >~ 1e16 x cells per wavelength" to the much weaker shape-noise branch. Cost: each cell keeps a
remainder of a few states (sub-count residue) -- a small store, like the carriers but per cell.

## What enormous count depth points to; limits (Philip: can we find the limit?)
Depth K = counts per cell the pattern uses. Bounds: lower K >~ 100-300 (today: below that rounding scrambles/creates energy, any
remainder rule); upper K <= N, the background occupancy per link (the move clamp: a cell cannot shift more tokens than it holds)
-> the clamp is a field ceiling, a natural nonlinearity (candidate: pair-creation / Schwinger offload).
Two readings of "enormous depth":
(a) the cell is not the floor: counts are finer constituents. Today's optimum scaled counts ~ resolution^3.3 (stencil-specific)
    ~ volume, i.e. constant counts per physical volume -- consistent with "a count = a finer cell"; depth then IS resolution,
    and the true floor is ell/K^(1/3).
(b) the pattern does not dilute: light stays a bundle above K_min, and wide-spread wave behaviour is an ensemble/guide effect.
Dilution limit: a pattern spreading as a classical wave over a shell R = 1e26 m, coherence depth 1 um: volume 1.3e47 m^3
(= 3e151 Planck cells, example only). Keeping K >= 100 everywhere needs >~ 1e4 x cells (count^2) per photon. Observation
(tier: observed): photoemission under faint light shows no accumulation delay (Lawrence & Beams 1928, < ~3e-9 s), whereas a
spread classical wave would need hnu/(I sigma) ~ 4e9 s at 1e-8 W/m^2 and ~4e13 s at 1e-12 W/m^2 on an atom-size 1e-20 m^2.
-> a finite floor forbids unlimited dilution: either depth is effectively unbounded (reading a) or the pattern stays bundled and
is absorbed whole (reading b, fits no-delay photoemission). Test available: diffracting packet at finite depth -- where the
amplitude falls below ~100 counts, does it freeze/scramble, or stay bundled?
Philip: the classical wave is itself an approximation -- caution. The dilution estimate assumed classical spreading, and the
many-token rule is itself a discretised classical (Maxwell-form) wave, so a diffraction run tests our approximation, not light.
What stands without it: whole-quantum absorption at a point with no accumulation delay; single faint-light arrivals that build an
interference pattern only as an ensemble (Taylor 1909, single-photon double-slit). The classical wave = the ensemble description;
a count rule must give single whole arrivals whose statistics follow it.

## Toward an actual floor (Philip: a real floor bounds coarse corrections, no unbounded infinitesimals)
Metres below are only a ratio to measured wavelengths (cells have no metric size).
A floor shows as: (1) dispersion v = c[1 - a (k ell)^2] (second-order stencil, a ~ 1/24..1/2, stencil-dependent);
(2) direction dependence at fixed energy; (3) a hard end of the spectrum at the zone edge (lambda = 2 ell), group speed -> 0 near it.
Upper bounds (observed tier, distance from redshift + cosmology):
- GRB 090510, 31 GeV vs keV within 0.86 s over ~2.3e17 s: |dv/v| < 3.7e-18 -> >= 6.6e8 - 2.3e9 cells per 31 GeV wavelength,
  ell < 2-6e-26 m.
- highest-energy cosmic ray 3.2e20 eV (lambda 3.9e-27 m) exists and propagates: if matter patterns use the same cells and need
  >= 2 cells per wavelength, ell < 1.9e-27 m (>= 10 cells: ~4e-28 m).
- Planck length 1.6e-35 m is G-inferred (tier: through G), not an observed floor.
No observed LOWER bound: nothing yet shows dispersion, anisotropy or a zone edge. Reading only: the cosmic-ray suppression near
5e19 eV is attributed to CMB pion production; a zone edge there would mean ell ~ 1e-26 m, and would also give dispersion at
31 GeV ~25x below the GRB bound (a = 1/24) -- not ruled out by these two alone; the two readings differ in composition/arrival signatures.
Payoff for coarse corrections: with ell < ~1e-26 m the leading correction for visible light is (k ell)^2/24 < ~1e-38; atomic-scale
coarse terms are bounded below ~1e-30; corrections only matter near the zone edge.

## Floor signatures in the many-token rule (floor.py; runs/tok/floor_*.log)
1. Dispersion (exact rule, single modes; matches the staggered second-order formula to all digits):
   dv/v = -a (k cell)^2 at long wavelength, a = 1/32 along an axis, 1/96 face diagonal, 1/287 body diagonal (x9 anisotropy).
   Packet speed falls to 0.94 / 0.76 / 0.56 / 0 of continuum at 8 / 4 / 3 / 2 cells per wavelength (axis).
   With a = 1/32 (worst direction) the GRB 090510 bound needs >= 5.8e8 cells per 31 GeV wavelength (ell < 7e-26 m); best direction
   3.3e8 face, 1.9e8 body diagonal (ell < 1.2e-25 / 2.1e-25 m). A cubic-like floor would also show sky-direction-dependent arrival at fixed energy (x9 in the term).
2. Zone edge: a plane driven above w_max = 2 arcsin(1/2) = 1.047/step (axis) does not radiate: far energy 1.0 (0.5 w_max),
   1.3 (0.8), 0.98 (0.95), then 4e-4 (1.05), 4e-5 (1.2), 1e-5 (1.5-2): a hard spectrum end, drive stays local (evanescent).
   Packets near the edge slow (centroid 0.02-0.09/step at 2.2-2.5 cells) and lose their turn structure (density .1-.2);
   (their launch is poor there: one-way gradient launch is inaccurate near the edge, so treat those numbers as qualitative).
3. Survival vs depth and wavelength (carry rule, 600 sites, error vs unrounded): error ~ 1/K and nearly independent of
   wavelength (K 1000: .12 at 2.5 cells, .09 at 8, .04 at 24; K 3000: .04 / .03 / .015). Survival threshold is set by depth
   (K >~ 1000 for 600 sites), not by wavelength -> no structure-set maximum energy from depth x edge in this rule: the highest
   pattern is fixed by the geometry (zone edge) alone.

Philip: neutrinos raised to allow for mechanisms beneath photons that may not be negligible for photons themselves.
Links to today: (1) the per-cell remainder store that removes drift (carry) could be such finer structure; (2) depth reading (a):
counts = finer constituents; (3) saturated carriers are transparent -> a finer, weakly coupled sea in equilibrium with light is
compatible with lossless, dispersionless arrival; what it would show is only where it is NOT in equilibrium (sporadic context).
Candidate background: relic neutrinos (~336 per cm^3 predicted, tier: inferred, not detected). Test idea: two coupled pattern
fields (light + weakly coupled finer field), check transparency once equilibrated and what light carries into a fresh region.

## The error as a pattern (errfield.py; runs/tok/errfield.log) -- Philip: "it could even be hidden in the error"
error field = integer run - unrounded run, circular packet lam 32.
- away (systematic rounding): 85-97 % of the error co-moves with the packet, dominant wavelength 31 (= the packet's), turn
  density +0.85 to +1.01 (same hand): the error is a copy of the packet itself, i.e. the drift -- a companion riding with it.
- carry: only 14-38 % co-moves; dominant wavelength often 2.2-3 cells (the zone edge, where packet speed -> 0) with low/mixed turn
  density: the error is shed at the edge scale and LEFT BEHIND along the path (a slow wake), plus some packet-scale part.
-> the error is structured, not noise: systematic remainders make a co-moving twin; carried remainders make an edge-scale
residue deposited along the path (cf. the trail behind the Saha-limit pulse). Philip: the neutrino was proposed from exactly
such a discrepancy (continuous beta spectrum: missing energy, plus the wrong spin statistics, Pauli 1930), detected 26 years later.

## Item 1: residue as a weakly coupled field -- do the books close? (books.py, debt.py, longW.py; runs/tok/books.log, debt.log, longW_*)
Exact rule invariant W = |p|^2 + |C|^2 - p.curlT(C)/2 (conserved to 4e-10 unrounded). Full fields p~ = p + Rp/2, C~ = C + Rc/2 obey
the exact rule driven by the remainder through the same curls (the remainder as a field coupled ~1/K).
- counts (tokens, push) conserved exactly, always.
- W of the full fields drifts exactly as W of the integer fields (K 1000, 3200 steps: +8.6e-3 both); the remainder holds only
  1e-8..1e-2 of W (bounded, |R| <= 1-2 counts per cell). The packet does NOT pay: its window energy matches the unrounded run;
  the excess appears outside it (edge-scale wake) -> created, not transferred.
- local energy debt (each cell rounds up/down to repay its own debt): worse (K 1000: +7e-2 vs +8.6e-3, turns .87 vs .99).
- long runs (periodic 1024, carry): W grows LINEARLY with steps, at a fixed absolute rate (relative rate 2.1e-5 / 1.8e-6 / 2.1e-8
  per step at K 300 / 1000 / 1e4, ~K^-2) -> rounding is a steady energy SOURCE of ~constant counts^2 per active cell per step,
  not a walk. away: loses first, then gains, faster.
-> books close for counts, not for the coarse quadratic energy. Structural reason (signed-permutation theorem): no nontrivial
linear integer rule conserves a quadratic exactly, and the remainder, being bounded, cannot hold a linearly growing difference.
Coarse energy can close only with (a) an integer rule whose energy is itself a count (linear, lattice-gas type), or (b) a carrier
that is debited -- a separate field that pays, not a per-cell remainder.
(Reading only: a steady W change per distance at relative rate ~K^-2 would be intensity-dependent; observed redshift is
achromatic and intensity-independent, so any such term must be negligible for real light.)
Philip: the "error" might just be from flawed approximations. Two layers: the reference (exact linear rule = discretised
classical wave) is itself an approximation, and the integer rule's rounding is our choice, not a known substrate rule. So the
wake / steady source is a property of linear integer rules (theorem) and of our references, not yet of light. Criterion before
reading anything into the error: it must survive changing the approximation (rounding rule, stencil, geometry); features that
change with each choice are artefacts. So far away vs carry already differ in sign and shape; only "counts exact, quadratic not"
and the ~K^-2 relative scaling are common.

## Coupled pair on the Kelvin lattice (kelvinpair.py; runs/tok/kelvinpair.log) -- first change of geometry
Exact incidence on the BCC graph (repo's 2-hex + 1-square triangle loops, discrete_curl.py): push on 7 links per site (4 hex,
3 square), circulation on 12 triangles per site, link weights 3:1 (Kelvin face/link), triangles uniform. Exact Bloch spectrum.
- per site: 1 zero (gradient), 2 transverse acoustic, 4 OPTICAL branches (gap at 2.0-2.3 rate units): internal oscillations
  the cubic rule does not have. Long-wave speed 0.7071, isotropic. Stability: Courant c dt/h <= 0.458 (cubic 0.577).
- spatial-only coefficient a (dv/v = -a (k h)^2, h = density-matched spacing):
  Kelvin: axis .0164, face .0164/.0230, body .0208, (3,2,1) .0177/.0217   -> spread 1.4x
  cubic:  axis .0417, face .0208, body .0139                              -> spread 3x
  BUT Kelvin is BIREFRINGENT off the symmetry axes: the two polarisations differ (face diagonal .0164 vs .0230); cubic is not.
- with time step at the same fraction (0.866) of each limit: Kelvin .0098 / .0164 / .0142 (spread 1.7x) vs cubic .031 / .010 /
  .0035 (9x).
-> relations that change with geometry: the coefficient a, the anisotropy (9x -> 1.7x), birefringence (absent -> present),
   optical branches (absent -> 4). So these are artefacts of the chosen lattice, not candidates. Common so far: second-order
   (k h)^2 dispersion, a zone edge, a gradient zero mode.
Philip: we have a uniform Python Kelvin lattice and two C++ ones (uniform, AMR) -- candidates for going larger.

## Integer coupled pair on the Kelvin lattice (kelvintok.py; runs/tok/kelvintok_*.log) -- survival under geometry change
Periodic BCC as two sublattices (np.roll), push on 7 links, circulation on 12 triangles, link weights 3:1, step factors 1/2.
- resolution (unrounded, band along x, 20 widths, E_y from the (0,2,0) square links at their own midpoints): shape error
  5.0e-2 / 1.3e-2 / 3.2e-3 / 8.8e-4 / 2.0e-4 at w 4..64 -> x4 per doubling (second order), same as cubic. (First attempt read
  E at the sites, ignoring link midpoints: a fake first order -- the measurement, not the lattice.)
- integer, w 16, vs unrounded (shape error / energy change / lag of the + half, at step 1600):
  K 1e3: away .66 / -43 % / 19.6 ; carry .17 / +2.2 % / 7.2
  K 1e4: away .042 / -0.17 % / 0.82 ; carry .020 / +0.033 % / 0.13
  K 1e5: away .0048 / +0.04 % / 0.085 ; carry .0018 / +0.02 % / 0.002
Survives the change of geometry (cubic -> Kelvin): counts exact; second-order convergence; error ~1/K; carry removes the drift at
sufficient depth and beats away (2.5x here, ~10x cubic); carry's energy change is a GAIN on both.
Does not survive: away's energy sign (cubic: loses then gains; Kelvin: loses strongly), the size of carry's advantage, the
dispersion coefficient and anisotropy, birefringence, optical branches.

## Long-run energy books on Kelvin (klong.py; runs/tok/klong_*.log)
Exact invariant of the Kelvin step: W = sum w p^2 + |C|^2 - C.Dp/2 (conserved to 6e-16 unrounded). 25600 steps, periodic.
carry: K 1e3 +2.1e-3 (400) .. +2.4e-2 (3200) .. +1.95e-1 (25600); K 1e4 +2.4e-4 (3200) .. +2.1e-3 (25600) -> LINEAR in steps,
       relative rate 7.6e-6 / 8.1e-8 per step at K 1e3 / 1e4 (~K^-2), always a gain. K 1e5: ~1e-6 then +2e-5 (at the noise).
away:  K 1e3 -9 % .. -19 % .. +18 %; K 1e4 wanders +-3e-3; K 1e5 +3.7e-3 growing -> erratic, sign and shape lattice-dependent.
-> SURVIVES the geometry change: with a per-cell remainder (carry), coarse energy grows linearly at a fixed absolute rate
(relative ~K^-2): a steady source, on cubic and Kelvin alike. Plain rounding's energy behaviour does not survive (artefact).

## Clamp ceiling (clamp.py; runs/tok/clamp.log, clamp_keep.log) -- item 3
Finite background N per link: |push| <= 2N. Wave train (lam 32, free push peak ~19500), right half after 1200 steps, f = 2N/peak.
dropped demand: energy .53 / .37 / .24 / .17 / .09 / .03 at f 1.2 / 1 / .8 / .6 / .4 / .2 (W the same): a pure absorber
  (counts exact, energy vanishes); 3rd harmonic ~3-5e-2.
kept demand (re-applied when room): energy .98 / .98 / .89 / .52 at f 1.2 / .8 / .4 / .2; peak = ceiling (flat-topped); SLOWS
  .46 / .42 / .32 / .31 (free .506); 3rd harmonic .14 / .65 / 1.4 / .83 -> saturation: intensity-dependent slowing and conversion
  to shorter wavelength (toward the zone edge).
-> the ceiling sets an energy scale separate from the zone edge: a maximum field (energy density ~N^2 per cell), not a
   wavelength. Dropped demand = where a destination (new pattern, pair-creation-like) would attach -> item 2.

## Item 2: light + finer field (twofield.py, twofield2.py; runs/tok/two_*, two2_*)
Finer field = second many-token pair on the same cells, speed .25 alone, ceiling N (demand kept), driven light at x 200
(lam 32), probe at 2400 (2200 sites), sponges at both ends.
- push-exchange coupling (pull light's push toward the finer field's): acts as friction -- light loses 97 %, the finer field
  gets almost none. Wrong coupling (dissipative by construction). Replaced by:
- symmetric circulation coupling k (C_L += [curl p_L + k curl p_F]/2, C_F += [k curl p_L + curl p_F/2]/2, pushes by the
  transpose; joint energy conserved unrounded). k .1, probe light power relative to uncoupled (2.03), over 24000 steps:
  unlimited finer field: .89 -> .81..85 steady; light carries a co-moving finer dressing (~4 % of its energy at k .1, 15 % at
     k .3) and the source also launches a SLOW finer part (front moving at .25) holding ~20 % (k .1) / 170 % (k .3).
  ceiling N 300:  first arrival .75, then .90 .92 .94 .97 .97 ... -> the path equilibrates and becomes transparent.
  ceiling N 1000: first arrival .49, then .76 .85 .89 .98 .89 ... .91-1.0 -> front pays, later light passes.
  ceiling N 3000: first arrival .93, then DECLINES to .64-.75 as the slow finer field builds up to its ceiling (loss starts when
     the slow part saturates).
  very low ceiling N 100 (6000 steps): .95, finer holds .01 -> saturated at once, drops out (transparent).
-> a weakly coupled finer field with finite capacity reproduces "the path equilibrates with the light": the first light into
a fresh region pays (25-50 %), later light passes at ~95-100 %. The front cost and the timing depend on the ceiling relative
to the dressing amplitude; a ceiling that is reached only by the slow part gives a delayed loss instead.

## Item 2 on the Kelvin lattice (ktwo.py; runs/tok/ktwo_*.log) -- survival check
Same set-up on the Kelvin pair (finer speed .354 alone; drive x 200, probe x 2400; 30000 steps). Probe light power relative to
uncoupled (~1.0), every 2000 steps from first arrival:
unlimited: .90 .90 .89 .99 1.00 1.02 1.02 1.01 .99 1.00 1.02   (cubic: steady .81-.85)
N 100:     .95 .88 .91 .91 .96 .97 .97 .94 .95 .96 .98        (cubic: .95, transparent)
N 300:     .82 .90 .90 .88 .89 .88 .85 .82 .82 .85 .92        (cubic: .75 -> .97)
N 1000:    .43 .72 .83 .96 .96 1.09 1.19 1.22 1.27 1.52 1.39  (cubic: .49 -> .9-1.0)
N 3000:    .92 .93 .93 .95 .91 .91 .93 .92 .89 .89 .87        (cubic: .93 -> .64-.75, delayed loss)
Survives: front pays then recovers (N 1000: first light .43 vs .49 cubic, later ~.96); very low ceiling ~transparent; large
ceiling -> slow delayed loss. Differs: unlimited (Kelvin recovers to 1.0 once the slow finer part arrives, cubic stays .8),
N 300 (no clean recovery on Kelvin), and late OVERSHOOT above 1 at N 1000 (to 1.5): the kept demand is an unbounded store that
releases energy back into light later -- a books problem of the "kept demand" choice, not physics. N maps to the dressing
amplitude differently on the two lattices, so N-by-N comparison is only qualitative.

## (b) Ceiling with a destination: pair creation (pairs.py, pairs_long.py; runs/tok/pairs*.log)
Push beyond the ceiling CREATES pairs on that link (count = excess tokens); pairs carry a current J (cold-plasma drift:
push -= 2J, J += n push / Qd; current energy 2 Qd J^2/n); the field energy above the ceiling goes into that current (rest cost 0).
Wave train as clamp.py (free peak ~19500), f = 2N/peak, after 1200 steps:
f 1.2: light out .58 / .56 (right / left); books 1.013 (field .62, current .39); 1.2e6 pairs, x 636-764 (the launch region)
f 0.8: light out .25 / .23; books 1.047 (field .39, current .66); 2.8e6 pairs
f 0.4: light out .06 / .03; books 1.11 (field .30, current .81); 5.8e6 pairs  (unstable later: blows up after ~2400 steps
       when the pair density makes the plasma rate too fast for the step)
Long run f .8 (periodic, 9600 steps): books 1.047 -> 1.053, field .37, current .68-.69: the error is made at creation and then
stays; the energy stays in the pairs' current, a localized oscillating pattern at the high-field region; little returns to light.
-> versus dropped demand (energy vanishes) and kept demand (unbounded store, later overshoot), a destination pattern closes the
books to ~5 % (creation-step accounting uses p^2 only, not the full invariant, plus J rounding -- fixable) and is stable after.
Light above the ceiling is converted into a new, localized, current-carrying pattern (pair-creation-like); transmission falls
with how far above the ceiling it is. Open: exact creation accounting, rest cost per pair, recombination (pairs -> light),
stability bound on pair density, Kelvin check.

## Handover summary (moved from agent.md, 2026-12-21)
   12-20 DONE (exp/2026/12/20/status.md; cross3d.py, ehlat.py): crossing packets in the moving-cell net: geometric 3-wave
   mixing even with linear springs, lone packet changes 15-170x more than a crossing -> cell motion cannot be light's layer.
   Quadratic bond/loop field + g (T-U)^2 (ehlat.py, implicit variational step): exactly linear at g 0, crossing share A^4 and
   lambda-independent (~1e-5), lone-packet self-change falls ~(spacing/lambda)^6 (ratio 10 at lambda 4 -> .004 at 16) = EH form
   reproduced; lattice residual = discrete-vs-continuum signpost. Inversion: s 1 push/flux runs intact; column s 1 had 44
   inverted; safe reruns (runs/col/): edge-made repeat STANDS, spacing-vs-strength and jet-rule match NOT supported.
   12-20 later: (cell/lambda)^6 residual as counts (Philip: cells have no metric size); receivers (recv.py): local take =
   ~0.1 lambda^2 x fluence, threshold no help -> whole-or-none not local; echo (echo.py) needs nonlinear receivers, decay =
   redistribution; exchange (exch.py): self-tuning receivers amplify preference, not all-or-none; Wheeler-Feynman/Landau notes;
   floats fine; integer rounding = per-pattern artefact ~(100/N)^1.8; tokens (tokens/tokorder/tokstream/costly.py): reversible
   token gas carries sound at 1/sqrt(3) but offloads (random) / holds (ordered, uniform front); Philip: damping = offload,
   persistence (streams, path equilibrates), not reversible (cost); costly rules settle but then stop exchanging (signal = free
   flight at speed 1, no transit offload); forced exchange = gas, collective .54, ~85 % offloaded. Open: ordered-but-active costly
   rule; source-spacing (Saha-limit) family.
   Evening 12-20: Saha limit (Philip: no carriers -> zero loss, infinite): settled costly background carries a pulse with no
   transit loss (launch costs ~1/3, path left rearranged); carriers (saha.py, carriers.py): aligned grid = shadowing artefact;
   random unlimited carriers = sink (decay length 134/379 at d 4/8); FINITE capacity (Philip) -> carriers fill with the
   background and then reject/re-emit: d 8 transparent after launch, d 4 front redirected but 90 % re-emitted. Displacement
   current (Philip: recover it "in a sense" in the macro): tokens so far = free flight or sound, not the coupled pair; integer
   linear lossless rules are signed permutations (a count never splits); unit-step integer pair unstable. Lowest H line ~ 0.8 x
   plasma frequency (Wigner-Seitz cell; Philip: raw void finite cutoff where protons stop knowing each other). e-e emission =
   redirection (no dipole); diamonds from congestion/redirection (Cherenkov, transition radiation). NEXT: coupled-pair token
   rule (circulation + occupancy) for the displacement-current macro; carrier density scan with finite capacity.
   Late 12-20 (exp/2026/12/20/status.md): single-token coupled pair = switching front (few counts -> switch, not wave). MANY
   tokens per link (pairq.py): carrier-free coupled pair = restoring, lossless, fixed speed, half-split -- displacement
   current "in a sense"; isotropic at long wavelength, crossing = rounding debris only (~K^-2); Ohmic conduction matches,
   strong carriers scatter (mirror limit), finite stores -> transparent. Resolution: unrounded x4 per doubling; integer
   counts set a floor, counts must grow ~x10 per doubling, finer beyond the optimum is worse. Drift (lattice-free):
   systematic rounding -> dv/v ~ c_b w/K; GRB 090510 (inferred) -> K/w >~ 1e16 unless remainders cancel; per-cell remainder
   (carry) removes drift, 10x less shape error, but all rules break below ~100-300 counts. Turns (helix.py): turn density
   holds <1 %; absorber turn count fractional, set by exposure not share. Floor signatures (floor.py): a = 1/32, 1/96, 1/287
   (axis/face/body, x9 anisotropy) -> >= 2-6e8 cells per 31 GeV wavelength; hard spectrum end above w_max (far energy
   1e-4..1e-5); no depth-set max energy. Planck length is G-tier; observed bounds use h, c, energies only. Error field
   (errfield.py) is a pattern: systematic = co-moving twin, carry = edge-scale wake left along the path (Pauli 1930 analogy).
   Philip: all particles are patterns; classical wave is an approximation; finer mechanisms may hide in the error.
   Evening items (status.md): (1) books: counts close exactly, coarse quadratic energy does not -- with a per-cell remainder
   it grows LINEARLY at relative rate ~K^-2 (steady source), on cubic AND Kelvin; remainder holds ~1e-5, packet does not pay,
   wake is created; local energy debt worse. Philip: the "error" may be flawed approximations -> criterion: only what survives
   changing rounding/stencil/geometry counts. (4) Kelvin port (kelvinpair.py exact Bloch, kelvintok.py integer, BCC sublattices,
   2-hex+1-sq triangles, weights 3:1): second order and 1/K survive; anisotropy 1.7x (cubic 9x), BIREFRINGENT off-axis,
   4 optical branches -- lattice artefacts. (3) ceiling (clamp.py): finite background caps field per cell; dropped demand =
   absorber, kept demand = slowing + 3rd harmonic (saturation). (2) light + finer field with ceiling (twofield2.py, ktwo.py):
   first light into a fresh region pays 25-50 %, later light ~95-100 % (path equilibrates) -- survives on Kelvin
   qualitatively; kept demand overshoots (unbounded store). (b) destination (pairs.py): excess above ceiling creates pairs
   carrying a plasma current; books close to ~5 % (creation accounting), energy stays in a localized current pattern.
