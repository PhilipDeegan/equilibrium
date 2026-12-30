# 2026-12-15

## Glow toy: toward Planck's tail (glow/glow.py, from 12-14 clock/glow.py; closed sheet, 517 sites, 12 nbrs)
- Symmetric absorption (reverse of the emission gain, --sym) vs worst-unit: no change (init 20: occupancy tail identical to 2-3
  digits). Absorption asymmetry is not the cause of the heavy tail.
- Zeroth law for packets: same total (20/site) started as lattice content / all size-1 / all size-10 / all size-20 packets ->
  identical end spectrum to 3 digits (80k ticks). The heavy tail (~s^-1.3) is the rule's equilibrium, not start memory.
- Cause: the box charged PER UNIT (b0 s (1 + occ)) and the site's relief is per unit too -> s cancels from the balance, nothing
  makes a big packet rare.
- Per-packet rule (--perpacket lin|log): a channel accepts one PACKET with willingness w(n_s) = b0/(1+n_s) (lin, plain count) or
  b0 ln(1+1/n_s) (log, Bose counting, imported); the site pays s x keep-value v = kappa (cap-n)/cap; absorption the reverse.
  Result: the opposite failure -- head ~ T/s (Rayleigh-Jeans-like), then a HARD cutoff where s v > w(0) (bounded willingness of
  an empty channel). lin kappa 0.1 init 30: 7.05 2.96 1.63 0.97 0.76 0.31 0.16 0.064 0.014 0 vs BE(T 7.5): 7.05 3.29 . 1.42 .
  0.82 . 0.53. lin and log nearly identical -> the imported log does no work; the count form suffices.
  Colour still shifts with energy (mean s 1.46 -> 2.10 at kappa 0.1, init 10 -> 30).
- Bracket: per-unit price -> tail too heavy (power law); per-packet price -> too light (cutoff). Planck's exponential sits between:
  big packets should be possible but need RARE emitters -- the tail of site content (hot sites). Here site content stays narrow, so
  the per-packet cutoff is sharp.

## glow2.py: Philip's two routes to rare big packets (footprint pooling; shells), per-packet willingness b0/(1+n), 931 sites, init 20
- Footprint (packet size s emitted from the pooled content of sites within r0/s, r0 12: 221/61/19/4/1 sites at s 1/2/4/8/16; drawn
  most loaded first; absorption spreads over the same footprint, least loaded first) vs single site: NO difference at kappa 0.3/
  0.6/1.0 (kappa 0.3: 2.88 1.44 0.87 0.40 0 vs 2.78 1.35 0.86 0.45 0.008).
- Shell ladders (2,5,11 vs 3,7,13; capacity 2 each; activation fill 0.2/0.4/0.6, outer first): single site emits 13-18 % as the
  first shell's line, deeper shells barely (0.1 %) or never fill; with footprint, shells never activate (fill stays below). The box
  spectrum is the same for both materials -- but trivially.
- Why: with per-packet willingness the channel occupancy is n_s ~ 1/(s v) - 1 (v = keep-value), a cutoff at s ~ 1/v; the lattice is
  uniform (deterministic cheapest-path conduction evens it), so v is the same everywhere and neither footprint nor shells have a
  fluctuation to act on. Both routes need a content SPREAD; the toy's conduction removes it.
Next: conduction with context (own clocks / random pairing instead of cheapest neighbour every tick), then rerun the 4 switches.
- CORRECTION: the lattice was NOT uniform (sd 4.6 at mean 10, already before context). Own clocks (1-8 ticks) and random-cheaper
  conduction change nothing (spectra equal to 2-3 digits). The real cause: keep-value kappa (cap-n)/cap barely varies with content
  (cap 60 >> n), so hot sites price big packets like cold ones.
- Counting keep-value v = kappa/(n+1) (marginal value of one more unit to a site holding n; --vcount): tails lengthen and shift with
  energy (kappa 2, init 10/20/40: mean size 1.66/2.06/2.61; init 80, random exchange: 3.35, nonzero to s 12). Ratios n(s+1)/n(s)
  rise then FALL (0.57 0.72 0.78 0.82 0.81 0.78 0.72 0.66 0.56 0.37 0.11): steeper than exponential at the end. Site contents are
  Poisson-like (sd ~ sqrt(mean): 3.67 at 11, 5.61 at 19.5), narrower than geometric (sd ~ mean) -> the spectral tail follows the
  content tail, and a Poisson tail is super-exponential. Unbiased random unit exchange (--randpick 2) gives the same.
- So: tail of spectrum = tail of emitter content (confirmed). Planck needs emitter contents spread geometrically (Bose counting per
  emitter); this toy's emitters are Poisson-like. Open: what in the rule makes per-emitter contents geometric (content-dependent
  exchange rates? pooled emitters = Philip's footprint, whose sum of geometric parts keeps an exponential tail).

## Bodies toy (bodies/bodies.py): Philip -- heating neighbours vs ejection is ONE rule; far takers are just more bodies.
4 sheets (127 sites each, 12 nbrs) in a row, gap 3, reach 5 (54 edge sites see another body), cap 200. Every site, every tick, one
move: the cheapest of (1 unit to a neighbour) or (a packet of s units to a site of another body within reach, s maximising the summed
gain sum_i [hold_k(i) - take_j(i)]); taker's willingness updates (side effects). Deterministic rule; seed only in start + order.
- Driven (body 0 centre heated, body 3 centre sink): steady conveyor, 3 far transfers/tick, ALL size 1, 100 % to the same target as
  the site's previous far transfer; drive 1/4/16 identical (one move per site per tick caps throughput). Frozen willingness: packets
  of 12-19 to the same target forever (the "same photon" control).
- Closed relaxation (body 0 hot at 50 / 150, others ~1): far packets 94-97 % size 1, 92-94 % same target again; bodies form a
  staircase (50/42/35/27 at t 3000) -- gaps are the bottleneck.
- Reading: side effects alone do not create variety here -- the feedback restores the same landscape each cycle, so the system
  locks into a fixed circuit (one target, one size): a line, not a spectrum. Big packets only in the first transient. Variety needs
  context the circuit cannot erase (several sources with unrelated timings, moving bodies, bodies of different make), or a packet rule
  that is not 'equalise the pair'.

## bodies2.py: more bodies + ejection activation Ea (Philip: a circuit is expected with too few bodies or activation energies off)
G x G bodies (R 4, 61 sites each), gap 2, reach 4, top row heated (3/tick on 7 centre sites each), bottom row sinks; a far
transfer needs summed gain > Ea of the emitting body (Ea uniform or lognormal spread per body = "different make").
- 16 bodies: Ea 0 -> circuit (all size 1, 100 % same target). Ea 5/20/60 -> bursts: packets 12-20, same-target 0.48-0.54 (sites
  alternate ~2 targets); uniform Ea gives 2 lines; spread Ea more lines (Ea 20 spread 0.7: sizes 6,7,8,12,13,18,20,21).
- More bodies + more variety merge the lines: Ea 20 spread 1.5: G 4: 6 lines; G 8: 0.51 0.21 0 0 0.06 0.03 0.04 0.01 0.05 0.04 ...
  to s 17; G 12: 0.70 0.075 0.019 0.072 0.059 0.018 0.012 then a continuous tail 0.002-0.006 to s 24 (17.5 far transfers/tick).
  -> circuit -> lines -> band as bodies and their variety grow, as Philip expected. Shape not Planck (spike at 1, flat long tail);
  same-target ~0.76 still. Contents wide (sd 0.5-0.6 x mean). Drive geometry (heated row, sink row) sets a gradient, not equilibrium.

## bodies3.py: closed many-body cavity (144 bodies, contents lognormal per body, mean 60, Ea spread 1.5, detector = centre body)
- Every closed run FREEZES within the first 1000 ticks (energy exact): Ea 0 / 1 / 5 / 20 -> far transfers 277k / 25k / 9k / 3.5k in
  ticks 0-1000, then 0 forever; body contents left unequal (sd 10 / 21 / 29 / 36 of mean 56). Ea 0 still freezes: an integer
  cheapest-path move needs n_k >= n_j + 2, so a staircase of 1 per hop holds (sandpile-like), and the detector receives nothing.
- Reading: the cost rule only moves energy downhill (gradient descent), so its equilibrium is static: nothing is exchanged once
  costs balance. Thermal equilibrium is dynamic (equal flows both ways, a black body keeps glowing). A deterministic rule can only
  have that if it is reversible / has inertia (energy that overshoots and swings back, like the lattice field's E <-> B), not a
  pure "go to the cheapest" descent. Same root as the cold-body freeze (12-14 metal.py) and the drive-locked circuits.

## Driven closed cavity (flowcube/flow.py; Philip: JeansCube without hole, some border cells inject, some steal -> active
equilibrium like laminar flow). Lattice field (reversible leapfrog), cavity 18x19x21, conductor walls; 64 source bonds on the x-lo
wall (soft current, sum of omegas 0.9/1.37/2.11, fixed per-bond signs), 64 sink bonds (resistive, gamma 0.2) on the opposite wall
(A, B) or a side wall (C). Exact ledger with the modified energy (cavity = in - out to 1e-12). t 9000.
- A (start empty): steady active state from t ~1500: power in 1.29 = out 1.27, cavity energy ~900-1000 (slow drift 1009 -> 898),
  energy map stationary (window-to-window corr 0.998, rel change 2.8 %, corr(t-300, t-2400) 0.995). Energy piles near the source
  (max/mean ~4).
- B (start with 1500 in a random field): still relaxing at t 9000 (1797 -> 1105, falling), map corr with A only 0.69 -> not yet
  the same state; slow drain = modes that barely touch the sink (cf. 12-14: modes coupled to nothing keep their energy). Source
  power is state-dependent: B's source delivers 0.3-0.6 vs A's 1.2 -- the source works against the field already present
  (it is a participant: injection depends on what is there).
- C (sink on a side wall): steady in = out (1.43/1.48), energy 1500 (more than A: a worse-placed sink holds more), map corr with
  A 0.91 (pattern dominated by the source region).
Open: run B to the end (does it reach A's state = unique steady state?); flux pattern (not only energy) without Poynting.
- Long runs (t 30-40k). CONFOUND found: --seed set both the start field and the source's per-bond signs (old B = different
  source). Split into --seed (start) and --srcseed (source).
  Same source, different start (empty vs 1500): maps converge, corr 0.950 / 0.969 / 0.984 / 0.988 at t 5/10/20/30k; same throughput
  (in = out = 1.22-1.25); energy 1085 vs 853 at 30k, still draining slowly (the excess sits in modes barely coupled to the sink;
  rel map diff 0.27). Source 2 from empty vs from 1500: corr 0.979, throughput 0.41 both.
  Different source patterns (both from empty): corr 0.74 and throughput 1.22 vs 0.41 (x3): the source's make sets the state.
  -> One active steady state per source/sink configuration, reached from any start (the approach is slow for weakly coupled
  modes); the state is set by the participants (source, sink, walls), not by the start.

## Magnetic energy in the box (flowcube/flow.py: per window, 1/2 E^2 on bonds = "electric", 1/2 B^2 on loops = "magnetic"; steady
part = 1/2 |time-mean field|^2, oscillating = rest). Sum bond + loop exceeds the conserved cavity energy by the leapfrog cross term
-dt/2 B.CE (~7 %).
- Driven steady state (A): bond 514 / loop 512, magnetic share 0.499 in every window; steady magnetic 0.00 (no persistent
  circulation, no "magnet"); steady electric 2.11, constant from t 1000 (0.4 %: static displacement left by the soft source =
  charge-like, does not grow).
- Source only, no sink: energy climbs (1823 -> 4035 -> 5154), share 0.499-0.500, same steady electric 2.11, steady magnetic 0.
- Free field (no source/sink, random start 1000): share 0.500, no steady parts.
-> Equipartition between bond and loop energy holds in the active steady state; driving and draining create no persistent
circulation. A magnet would need a source of circulation (a current loop / rotating participant), not oscillating injection.

## Magnet domains (magnet/domains.py; Philip: alignment changes by groups forced into a new equilibrium, not single electrons).
Reference structure: Sethna's zero-temperature random-field model (deterministic rule, randomised context). Kelvin/BCC 24^3 x2 =
27648 sites, 8 nbrs, circulation sense +-1, alignment J 1, fixed random local preference sd R (impurities/strain), bias ramped
-12 -> 12 -> -12 in 0.01; a site flips only when its own cost favours it, flips push neighbours (avalanche). Seed 1.
- R 1: no flip until bias +4.20, then ONE avalanche flips the whole sample (and back at -4.42): nucleation barrier, square loop.
- R 2: loop +-2.7, 238 single/pair flips then two near-total avalanches (0.99).
- R 3: loop +-1.85, small avalanches + 2 sample-spanning (0.94).
- R 4: loop +-1.45, avalanche sizes spread over 4 decades (3769 709 415 192 101 51 26 9 2 in log bins 1 .. 4305), largest 12 %:
  Barkhausen-like.
- R 6: loop +-1.0, smooth M(h), largest avalanche 146 sites.
-> Groups, thresholds and avalanches come out of the neighbour rule + varied make; disorder decides snap (clean iron, one
  nucleus) vs crackle (Barkhausen) vs smooth. Not yet: heat (Curie), bias during cooling (paleomagnetic lock-in), domain shapes.

## Magnetised box inside a big domain (magshell/magshell.py; Philip: inner pseudo-JeansCube, far boundary only detects). Lattice
field in n^3 with an 8-cell sponge; magnetisation M = 1 along z imposed as fixed loop circulation m on the material's loops
(E += dt C^T (B - m): B - m plays H), ramped over 60, run to static (bond energy -> 0.01-0.15). Bz read from loops along lines.
- Hollow box (side 24, wall 3): wall Bz +0.96-0.97; cavity centre +0.025 (n 64) -> +0.005 (n 96): ~zero inside, as for an ideally
  magnetised spherical shell (exact 0); residual shrinks with the domain. Outside on the equator: return field -0.04 to -0.06
  (opposite sign), falling; loop-energy density slope r^-5.6 at r 13-30 (dipole -6; near field + sponge at the end: -4.75 at
  30-40). Cavity holds 0.2-0.3 % of the loop energy, outside 13 %.
- Solid cube (same outer size): inside +0.71-0.82 (a uniformly magnetised sphere gives 2/3, a cube ~0.7 at the centre), outside
  return -0.17 -> -0.02.
- Bar 8x8x24 along z: inside +0.95 (long bar: little demagnetisation); on axis beyond the pole +0.44 at the end face -> +0.045 at
  r 23 (field leaving the pole); equator return -0.045 -> -0.001; outside slope -7.3 (near field of a long bar).
-> Magnetostatics reproduced on the lattice from a fixed loop circulation: hollow magnet = field-free inside, dipole outside,
  return field on the equator, solid cube ~0.7 M inside, bar poles. Outside, the static field is present in the substrate's loops
  (13 % of the energy outside the hollow box) whether or not a second body is there.

## Medium + Aharonov-Bohm (magshell.py --mu, --torus). A = -sum dt E on bonds (B = C A exactly; leapfrog keeps A transverse:
the substrate picks the Coulomb gauge by itself, no choice made).
- Medium: non-material loops respond, H = B/mu (fills outside AND cavity; mu > 1 para, < 1 dia). Hollow box, n 64:
  mu 2: cavity centre Bz +0.12, outside on axis +0.18-0.27 (field drawn into the medium, reaches further);
  mu 1: cavity ~+0.025; mu 0.7: cavity ~0, outside on axis +0.12-0.14. Outside falloff slope unchanged (-5.1/-5.2).
  The outside field is there in all three; the medium sets its strength and how much leaks into the cavity.
- AB: toroid R0 10, tube radius 3, magnetisation around the ring (closed, no poles), n 64. B confined: 0.47 inside, 3e-2 at the
  surface shell, 2.5e-3 one cell out, 4e-4 at 3, 3.5e-5 at 8. Circulation of A: path linking the tube r 6 -27.19, r 9 -27.26
  (path-independent, = flux; M pi a^2 = 28.3; crude local-fit flux 22.9 underestimates at the tube edge); non-linking paths
  -0.013 and 0.000. On the linking paths |A| up to 1.4-1.6 where |B| <= 5e-4 and E = 0.
  -> A outside is a real substrate state: the bonds' accumulated displacement left by the ramp-up, no B, no E, carrying the
  enclosed flux as a count around any linking loop. A participant going around it (a charge wave) would read the holonomy.
  Next: send a wave around both sides of the toroid and read the phase/interference shift (needs a charged/phase carrier:
  the lattice field itself is neutral, so it does not see A).
- AB with an IMPOSED coarse carrier (magshell/ab.py): diffuse wave on BCC sites, each hop advances its cycle by q*A_bond (the
  imported piece = what "charge" means operationally); blocked from the tube + 1 cell (never in B), start packet prepared in the
  local gauge (residual 1.3e-4); passes both sides of the tube (through the hole and outside), dose read on a line behind.
  k 0.8, screen 12 behind: pattern difference vs q*flux 0: 0.5pi 0.064, 1pi 0.086, 1.5pi 0.064, 2pi 0.0024 (3 % of the pi
  change). At pi the dark fringe moves from x 5.5-7.5 to the centre line (x ~10); 2pi restores the zero-flux pattern.
  k 1.6, screen 8: same signature but weak (pi 0.019, 2pi 0.0039; little overlap of the two paths).
  -> Shift set by the enclosed flux only, periodic in 2pi/q, carrier never touches B or E. Proton = same (charge sets period,
  mass only the wavelength); neutron (q 0) = no shift.
  Philip: carrier on top of the cells is fine as a coarse idealisation; the path is to raise resolution and convert it to a
  cell-based structure (first back-reaction, then a substrate-made particle).
- Step 1, back-reaction (magshell/abback.py): carrier flow feeds the bonds (dE/dt = C^T(B - m) - J, dA/dt = -E, J = -2 kappa q
  Im(psi_e* U psi_o)), start E from a Poisson solve (Gauss-consistent), RK4 dt 0.05 for everything, t 30.
  kappa 1: pattern change pi 0.0865, 2pi 0.0022 (same as without back-reaction). kappa 20: pi 0.0863, 2pi 0.0059; field energy
  0.035 (pi) / 0.14 (2pi): scales as charge^2 (the carrier's own Coulomb field + radiation). Gauss drift <= 1.5e-3.
  Ledger drift 3 % of the carrier energy, identical at q 0 (uncoupled) -> RK4 truncation (scales dt^5: 32x smaller at dt/2),
  not the coupling.
  Caveat: q*flux here is swept via q at fixed flux, so the 2pi run carries twice the charge (twice the self-field): the
  kappa 20 2pi residual 0.0059 is that, not a broken period. Clean test: sweep the flux (scale the toroid) at fixed q.
  Fixed-charge flux sweep (abback.py --fluxscale, kappa 20, q fixed, toroid scaled 0/1/2x): pattern change pi 0.0869,
  2pi 0.0025 (vs 0.0059 when q was doubled instead). Carrier self-field energy now the same in all three (0.035).
  -> AB period in flux holds with a back-reacting carrier; the earlier residual was the doubled charge. Remaining 2pi residual
  0.0025 ~ same as without back-reaction (B leakage 2.5e-3 at the carrier's closest approach + start-gauge region).
  Philip: intermediate idealisations allowed: at higher resolution impose the particle onto a cell / set of cells (an
  imposed rule there, like the JeansCube wall), before it is a free substrate structure.
- Refined carrier, coarse magnet (magshell/abfine.py): carrier on a x3 finer BCC (h 1/3, 0.9 M sites) in a box around its path;
  magnet at L0 (n 64). Fine bond displacement = coarse site vector fits (a = 1/2 sum A_b d_b), linear interpolation, integrated
  along each fine bond (coarse bond = 3 collinear fine bonds for odd ratio). Hop 9 = same long-wavelength dispersion, dt/9.
  Flux count through the interface: fine square -27.201 vs coarse same square -27.179 (0.08 %); non-linking 1e-4.
  AB (fixed q, flux x0/x1/x2): pattern change pi 0.475, 2pi 0.0030 (0.6 % of the pi change; coarse uniform run 3 %). Dark fringe
  x 8 -> x 10-11 at pi; 2pi profile equals 0 to 3 digits. (Box edges absorb the packet flanks; larger effect than coarse = more
  overlap of the two paths in the narrower box + finer carrier.)
  -> Mixed resolution works: magnet coarse, particle fine, flux count carried across the interface; AB period intact.

## Bell step 1a: wire-grid polarizers at wave level (polar/polar.py). Lattice field n 48, periodic in x, y, sponge at z ends;
soft plane-wave source (bond drive along the polarization, omega 0.5, lambda ~15), grids = conductor wires (E frozen on bonds,
thickness 2, spacing 4 for 0/90, 3 sqrt 2 for 45/135 so they tile the periodic box) at z 18/24/30; label = transmission axis;
transmitted energy and axis angle (cell vector a = 1/2 sum E_b d_b) averaged over the last 100 of t 300, behind z 37.
Incident x (0 deg), relative to no grid (768): grid 0 0.739 | 90 0.032 (extinction 4 % of the aligned grid) | 45 0.443 and 135
0.443 (= 0.60 of the aligned grid, Malus 0.5; axis +-46.6 deg) | 0,90 0.020 | 0,45,90 0.139 (= 0.19 of what passes grid 0; ideal
grids 0.25; axis +64.5, leakage mixes) | 0,135,90 identical | 0,90,45 0.032 | 45,0,90 0.019.
-> Middle grid raises crossed-pair transmission x7; outside it does nothing. Wave level reproduced (grid participants re-radiate
along their own axis). Grids are imperfect (thin-wire lattice limits: leakage 3-4 %, oblique 0.60 not 0.5). Only 0/45/90/135
tile the periodic box; finer angles need a non-periodic box.
Thickness/spacing check (grid 90 alone): thick 0.9 sp 4 16 % leak; 1.5/4 16 %; 2/4 3.2 %; 2/3 1.2 % (of no grid).
- Bell step 1b: threshold receivers behind the grids (polar/clicks.py). One pulse (sin^2, T 60); 2304 receivers (resonant
  2-axis oscillators, one per cell in a plane behind grid slot 3), one-way readers, exact oscillator step; preload = content uniform
  in [0, theta) with random phase/direction (context), 4 seeds; dark count 0 (no field -> no clicks). Intensity measure = content
  delivered to an empty receiver: 0 0.724, 45 0.447, 0/45/90 0.153, 0/90 0.037, 90 0.054.
  (A) content stored IN the resonant cycle (phase-coherent with the wave): clicks ~ amplitude, log-slope 0.52-0.59 at every
  threshold (0/45/90 gives 0.30-0.37 of no-grid for intensity 0.15; crossed 0.14-0.19 for 0.037). Interference of stored and
  incoming cycles: gain ~ a0 d cos(phase) -> linear in d.
  (B) content in a SEPARATE store, the cycle starts empty, its uptake adds to the store: clicks = intensity, log-slope 0.99/1.02/
  1.07 for threshold 1/4/16 x delivery (saturates at 0.25). Weak pulses: only the store density near threshold matters, so linear
  for any smooth context spread, not just uniform.
  -> Born-like click counts (Malus in counts) come from receivers whose reserve is not phase-locked to the incoming wave; a
  receiver that stores in the same cycle it receives with counts amplitude. Deterministic rule + randomised context, no
  probability put in. Next: step 2, the relay (canal re-orientation rule), with these (B) receivers as the detectors.

## Bell step 2-3: the relay (relay/relay.py; 11-03 doc/dst_versus.md design). Pair shares a canal orientation (hidden); each side =
grid at its setting + type-B receiver (click iff own stored context u < transmitted share, as step 1b); outcome = click / no click.
Relay rule: the first measurement in the substrate frame re-orients the canal to its setting (click) or the perpendicular (no
click); the far side then reads the canal through its own grid. 2e6 pairs per setting pair.
- No relay (local): S 1.414, 30 deg 0.625 (= 07-16 stage 1), 0/120/240 0.375 (>= 1/3).
- Relay, ideal grid: S 2.828 (Tsirelson, saturated, not exceeded), 30 deg 0.750, 0/120/240 0.250; B's rate 0.500 whatever A's
  setting (no signalling); same with A always first (ordering irrelevant).
- Relay, canal PRE-ORIENTED (spread 20 deg): correlations still QM (S 2.828) but B's rate depends on A's setting: 0.89 / 0.60 / 0.50
  / 0.89 for a 0/30/45/90 -> SIGNALS. No-signalling needs the canal to carry no orientation before the first measurement (its
  first outcome 50/50 at any setting = what QM's maximally mixed half-state says).
- Relay, lattice grid law (step 1a imperfect grids: transmission 0.74, leak, oblique 0.60): S 2.058, 30 deg 0.689, 0/120/240 0.336,
  and B's rate 0.37-0.43 with A's setting -> signals too: the rule treats "lost in the grid" as the perpendicular outcome. A
  relay must distinguish "taken by the perpendicular" from "not taken at all" (loss must leave the canal unchanged).
-> The relay is the projection rule written as a substrate rule: it reproduces QM exactly and stops at Tsirelson, but only under
  two conditions that now are requirements on the canal: (1) no orientation before the first measurement, (2) re-orientation only
  on a definite take (a or a-perp), never on loss. Both are checkable, and both fail in the obvious implementations. Still open:
  what physical structure re-orients without propagation (speed bar >~1e4 c), and the rule-formed canal (11-03 step 2b).
- Physical canal (relay/canal.py): a band of 24 links between the ends, each an orientation (angle mod 180, carried as 2x angle),
  neighbours pull to align (overdamped twist, stiffness K); source makes the whole band one orientation, isotropic across runs; the
  first side's definite take (click -> setting, no click -> perpendicular) clamps its end; far end read after delay tau; loss = no
  take = no clamp. Settle time (2N/pi)^2/K. 1e6 pairs per setting pair.
  delay/settle 0-0.1: S 1.414 (local); 0.3: 1.613; 1: 2.479; 3: 2.824 (30 deg 0.7495, 0/120/240 0.2508). S crosses 2 at ~0.55 settle.
  Never above 2 sqrt 2. B's rate vs A's setting flat at EVERY delay (spread <= 0.001 = noise): partial relaxation does not signal.
  Loss 30 % (no clamp): S 2.40, still no signalling -> condition 2 met structurally (only a take moves the band).
  -> A stiff orientation band does the relay: Tsirelson, no signalling at any delay, loss-safe, condition 1 = isotropic source.
  Bar: settle time < ~0.5 D / c_ambient for S > 2; experiments' >= 1e4 c -> settle <= ~1e-4 D/c -> twist stiffness bar.
  Open: what substrate structure the band is (candidate: base layer as unbreakable elastic band, memory 11-28) and why it is so
  stiff in twist yet invisible to light (sub-wavelength); spin 1/2 would carry the angle itself (period 360), photon 2x angle.

## 720 deg as band topology (spinor/belt.py; Philip: base layer = unbreakable elastic band; Dirac belt / plate trick). BCC ball, each
site a 3D orientation (unit quaternion, q ~ -q), neighbour cost 3 - tr(R_i^T R_j); outer shell held (surroundings), core turned
N x 360 about z; start = smooth radial twist + noise, 2 seeds; relax by small local steps (no jumps), 8000 steps.
- No bond limit (tears allowed: a bond may reach 180 deg at finite cost): 1 and 2 turns both relax to 0 at n 16/24/32 (n 32
  plateau ~5470 then collapse = a tear sweeping through).
- Finite stretch (bond turn limit 150 deg, barrier cost; Philip's "unbreakable, finite stretch"), rin 0.25:
    turns      n 24            n 32            n 40
    0          0 / 0           0 / 0           0 / 0
    1          2990 / 2990     4347 / 4347     5812 / 5812   (no axis tilt: stays a pure twist; energy ~ size, continuum scaling)
    2          0 / 0           0 / 0           0 / 1054      (unwinds by tilting the axis, max tilt 90; n 40 seed 2 not done in 8000)
    3          3663 / 3479     5074 / 4347     7266 / 6581   (n 32 seed 2 = exactly the 1-turn state; others still relaxing)
-> With an unbreakable band, one turn of an attached core is a lasting state and two turns relax to nothing: the 720 deg (Z2)
  property from band topology on the Kelvin lattice, at three resolutions. If tears are allowed it disappears -- the finite
  stretch is what makes it. Spin 1/2 = an object whose connection to its surroundings is this band (no internal 4D space).
  Same band as the Bell canal (twist-stiff, orientation carrier). Paper link: Quinta & Andre arXiv 2610.33160 (entanglement
  classes = link classes; Borromean test for the canal picture).

## Coil parity check (proton = dense coil, 11-30/12-01 pitch runs; Philip: electron/proton are flux tubes = bands, neutron =
folded/compressed proton). From the seed code + 12-01 logs, no new run:
- Seed (knot_cpp.py): psi = chi(x) v, chi = envelope x exp(i q Omega/2): phase from the solid angle = the strand's Seifert framing,
  so the phase-framed self-linking (Wr + Tw) of the strand is 0 by construction (even), and the spinor direction v is uniform (no
  frame twist). The coil's spin 1/2 is supplied by the Dirac walk's 4 components, not by the coil's band class.
- Torus-framed count = poloidal turns x passes (p Qt): z-axis run 8 -> 6 -> 4 in pairs (parity kept); [111] run 8 -> 7 -> 5 ->
  3/4 flicker -> 3 (parity changes), losses through core zeros (min rho 0.00-0.04 on the centre line).
-> In the current walk the coil's count parity is NOT protected: rho -> 0 at a core is a tear (the band cut), exactly the
  no-limit belt case. The belt result says protection needs no tears = a density floor, i.e. Philip's "base layer never empty,
  no holes" (11-28). Requirements for a coil to be a fermion by its own band: odd framing count in the seed (e.g. phase twisted
  once per circuit relative to the Seifert framing) and a rule where cores never reach zero.

## Two-component tube survival (tube/survival.py; Philip: flux tube frictionless, two components each at c; stochastic survival)
Walk (CppWalk, m 0.8, xi 3), sphere R 36, vortex ring r0 10, modes lockstep / coreless (R uniform) / R ring linked once / twice /
unlinked; jitter + noise seeds. Smoke (T 300): all modes break up (cores 840 -> 2000-9000 cells, min density 0.003-0.07). Cause:
the walk's uniform mass term locks L and R everywhere; different windings mismatch the relative phase across all space and
excite the other branch. Philip: no mass term per se -- mass is part of what makes structures preferred states. -> the uniform
m is an import; locking should come from the structure only (vacuum = two free at-c components). Next: massless background with
structure-generated coupling (needs per-cell coupling in step_walk), then the survival/link-parity test.
  Philip: don't forget the cell-size gradient a structure imposes (not tangential). -> candidate: L<->R coupling = reflection
  at cell-size steps across faces (impedance), set by the structure's depletion; zero in uniform vacuum; no chosen mass rule.

## Cell-size gradient as the L<->R coupling, 1D prototype (step/step1d.py, step/gap1d.py). L moves right, R left, one cell per tick;
at each face the cell-size ratio sets transmission / reflection (impedance Z ~ cell size, orthogonal 2x2: energy exact to 1e-12).
- Step x2 in cell size, tanh width w, pulse wavelength 16: reflected 0.111 (sharp = ((Z2-Z1)/(Z2+Z1))^2 exactly) | w 1: 0.068 |
  2: 0.021 | 4: 6.1e-4 | 8: 1.3e-7 | 16: 1.8e-15 | 32: 5e-28 (floor). Uniform vacuum: 0 (L, R free).
  -> rebound large at sharp (particle-scale) gradients, exponentially nil at smooth (star-scale) ones; same rule.
- Periodic modulation (160 periods of 8 cells, log-amplitude d): transmission gap at the Bragg wavelength 16, widening with d
  (d 0.05: only lam 16 blocked; 0.1: 15-17 cut; 0.2: 15-17 zero, 18 at 0.09). A gap = the massive-Dirac dispersion (omega^2 =
  m^2 + k^2 around it): structure-made gradients couple L and R into a mass, with no mass term; strength set by the gradient.
Next: structure-made (depletion -> cell size) gradient in the 3D walk; a localized self-made gradient that traps its own content.

## Macro GR check: lensing factor 2 (lens/lens.py; Philip: how a proton imposes its gradient may be unknowable, but GR corrections
must come out in the macro). Weak-field GR = medium with eps = mu = 1 + 2GM/(r c^2) (isotropic coords). Lattice field 80^3,
softened point mass delta = 2m/sqrt(r^2 + 9), m 0.5; pencil beam (width 4, omega 1) at impact b 12, centroid read 29 past the mass.
- Centroid shift vs no mass: capacity only -1.362, inertia only -1.381, both -2.999 cells -> both / single = 2.19 (GR 2; the
  excess ~ softening + delta not small near the beam). Absolute deflection (shift / 29 = 0.047 / 0.103) is below the point-mass
  4m/b = 0.167: the beam samples b 8-16, softening 3, and the bend accumulates along the whole path -- not a clean absolute
  measure yet.
- Back-scatter: not resolved -- the source sits in the medium (delta 0.03), so its own emission changes (through 629 -> 688);
  back / through 1.074 none, 1.058 / 1.059 single, 1.041 both. Needs a time-gated reflection measure, source outside the medium.
-> On the lattice the GR factor 2 comes from changing BOTH bond capacity and loop inertia (cell size and tick rate together);
  either alone gives the Newtonian half. The 1D result says equal change = matched impedance = no rebound (to check in 3D).
- Profiles (Philip: falloff unknown, may be linear or sectioned): inv = 1/r softened; sect = linear core r < 6 joined C1 to 2m/r;
  lin = linear with finite reach 24. Beams at b 12 and 18; centroid shift (cells), cap only vs both:
    inv   b12 -1.36 / -3.00 (x2.20)   b18 -1.13 / -2.44 (x2.16)   bend b12/b18 1.23
    sect  b12 -1.49 / -3.34 (x2.23)   b18 -1.22 / -2.66 (x2.18)   bend b12/b18 1.26
    lin   b12 -2.86 / -5.85 (x2.04)   b18 -2.93 / -6.15 (x2.10)   bend b12/b18 0.95
  -> factor 2 holds for every profile (2.04-2.23): capacity + inertia together, independent of the falloff. The b-scaling
  separates profiles: 1/r and sectioned (outer 1/r) bend more at smaller b (1.23-1.26; point-mass 1.5 not reached because the
  detector is only 29 past the mass and a 1/r medium keeps bending beyond it), linear-with-reach bends the same at both (0.95,
  constant gradient). The inner section (r < 6) does not show for beams outside it (sect ~ inv).
  Back-scatter with the source outside the medium (lin): excess 0.05-0.22 (cap) vs 1.24-1.28 (both) of ~650 through: <= 0.2 %,
  ordering opposite to the 1D impedance prediction; at these smooth gradients (scale >> wavelength ~8) reflection is expected
  ~0 for both (1D: e^-large), so this residue is not a test of matching. Needs a sharp gradient to test rebound in 3D.

## Moat around a held object (12-13 swap rule, gate/moattime.py; logs moat/mt_n56_R*_s*.log). n 56, E 1.25, R 5/7/9, seeds 5/6, 300k.
NOT STATIONARY: every ball still shrinking at 300k (R 5: 808 -> 549 / 460; R 7: 2362 -> 1986 / 2095; R 9: 5402 -> 4838 / 4843): in
the bigger box the vapour capacity at E 1.25 exceeds what n 40 held, so these are again partly evaporation wakes; zero-crossing
moves out 4-6 -> 10-12 with time. Late profiles (d 1-9 from the surface): R 5 -0.21..-0.04, R 7 -0.15..-0.02, R 9 -0.11..-0.02:
depth does NOT grow with the ball (shallower for bigger balls); reach ~8-10 for all. Not usable for the scaling question.
Fix next: pre-fill the vapour at its equilibrium level (or box sized so vapour capacity < ball), check size flat over >= 100k, then
read shape / depth vs held amount.

## Held object at its floor (moat/floor.py; Philip: missing discrete floor -- a proton would be smaller if it could be). BCC ball
R 18 (48869 cells), outer shell held; core r < 3.5 (339 cells) held contracted to x0.8 (at its floor). Two substrate responses:
- Elastic (cells joined by nearest + second-neighbour springs, core bonds shortened): displacement falls ~r^-3.1 (infinite-medium
  centre of dilatation r^-2, steepened by the held shell), but cell size outside is FLAT: +7.3e-4 from r 7 to 15 (the shell's uniform
  1/R^3 stretch), no falloff -> an elastic substrate gives NO far cell-size field (classic: a point contraction changes no volume
  outside, pure shear).
- Counting (each cell's size = mean of its neighbours, core at the floor, shell 1): deficit -0.10 (r 5) -> -0.004 (r 16), fits
  A (1/r - 1/R_eff) to 0.6 % (R_eff 17.5 = the held shell): exact 1/r, the Gauss-law form.
-> A held, floored object gives a 1/r cell-size field only if cell sizes settle as a scalar count (neighbour averaging = flux
  through every shell conserved); if cells respond as an elastic solid, nothing reaches the far field. The macro (1/r, lensing)
  therefore requires the counting kind of response: what the substrate conserves shell by shell, not how it strains.
  Philip: real structures span many orders of magnitude of discrete cells; the actual discrete difference is likely computationally
  irreducible. -> floor.py speaks only to the COARSE response class (what the many-cell average must look like): its continuum
  limit has to be counting-like (scalar, shell-conserved -> Laplace -> 1/r), not elastic-like; the discrete rule underneath is not
  settled by an 18-cell toy and may only be reachable through such coarse constraints.
  Doubled resolution (Philip: a toy should show a difference when the resolution doubles): same geometry in cells of half size
  (R 36, core 7, 390629 cells). Counting: still exact 1/r (fit residual 0.18 % -> 0.19 %), amplitude A -0.769 -> -0.823 vs the
  continuum -0.869 (error 0.100 -> 0.046: halves = first-order convergence to the continuum; the core surface is resolved better);
  at r 6/9/12: -0.086/-0.042/-0.020 -> -0.091/-0.045/-0.022. Elastic: far cell size still flat (+7.3e-4 -> +8.0e-4, uniform stretch
  from the held shell), displacement r^-3.1 -> -3.4. -> The class difference (elastic: no far field; counting: 1/r) does not move
  with resolution; only the counting amplitude moves, converging. So the toy's claim is about the class, and it survives refinement.

# Handover summary (moved from agent.md, 2026-12-16)

## A-12. 2026-12-15 (details: exp/2026/12/15/status.md; code glow/glow{,2}.py, bodies/bodies{,2,3}.py, flowcube/flow.py,
magnet/domains.py, magshell/{magshell,ab,abback,abfine}.py; imports 12/14/jeans/cube.py, 12/07/receiver/bloch.py)
Glow / bodies (Philip: hot iron spreads over many nucleons; deeper shells; each emission makes its receiver less willing = same rule
as heating neighbours vs ejecting; far takers are just more bodies; circuit expected with too few bodies / wrong activation):
- glow sym absorption: no change; 4 starts at same total -> identical spectrum (zeroth law passes), heavy tail is the rule's own.
  Per-packet price: RJ-like head, hard cutoff s ~ 1/v. Footprint pooling / shells / own clocks / random conduction: no change.
  Keep-value kappa/(n+1): longer tail + Wien shift, but contents Poisson (sd ~ sqrt mean) -> super-exponential end; Planck needs a
  geometric content spread (sd ~ mean), which memoryless triggering gives.
- bodies: driven = conveyor of size-1 packets to one target; Ea > 0 -> bursts 12-20; spread Ea + more bodies -> lines merge into a
  band. Closed (bodies3): all freeze within 1000 ticks (cost rule = gradient descent, integer staircases, activation holds
  metastable) -> thermal equilibrium needs reversible motion; the field has it. Philip: ideal closed system -> perfect equilibrium.
Driven cavity (flow.py; Philip: JeansCube without hole, some border cells inject, some steal -> active equilibrium like laminar
flow): exact ledger (Delta H with the -dt/2 (C^T B).delta term). One steady state per source/sink arrangement, reached from any
start (empty vs 1500: map corr 0.95 -> 0.988, same throughput); different source patterns 0.74 / throughput x3; the source's
delivery depends on the field present. Bond/loop energy 0.499/0.501 (equipartition in flow), no persistent circulation.
Magnets (Philip: neighbours align, heat breaks it, context picks direction; groups must be forced into a new equilibrium):
- domains.py (random-field model on BCC, Sethna reference): disorder sets snap (one avalanche) / crackle (avalanches over 4
  decades, Barkhausen) / smooth. Not yet: heat (Curie), cooling in a bias, domain shapes (flux closure).
- magshell.py (fixed loop circulation m, E += dt C^T(w B - m), sponge): hollow magnetised box ~field-free inside (+0.025 -> +0.005
  with domain size), dipole outside (r^-5.6 -> -6), return field on the equator; solid cube ~0.7 M; bar poles. Medium (H = B/mu
  outside and in cavity): strength changes, presence not (Philip: substrate outside is there either way).
- AB: A = -sum dt E on bonds, leapfrog keeps it transverse (substrate picks Coulomb gauge). Toroid: B confined (2.5e-3 one cell
  out), circulation of A on linking paths -27.19/-27.26 (path-independent = flux), non-linking 0. Neutral field cannot show AB
  (linear superposition; light shows none in nature). Imposed coarse carrier (hop phase q A, never in B): pattern change pi 0.086,
  2pi 0.0024. Back-reaction (abback.py, Gauss-consistent start, J into E): fixed-charge flux sweep pi 0.087, 2pi 0.0025.
  Refined carrier x3 on fine BCC, magnet L0 (abfine.py; fine A = interpolated coarse site vectors integrated along fine bonds):
  flux count fine -27.201 vs coarse -27.179, AB pi 0.475, 2pi 0.0030 (0.6 %). Mixed resolution works.
- Philip (memory project_imposed_coarse_particles): imposed particles OK; ladder = layer on top -> imposed onto a cell set (like the
  JeansCube wall), context rules for spread (diffuse electron needs room) -> substrate-made; refine only the particles, magnet L0.
- Polarizer paradox = sieve picture invalidated, wave theory fine; Bell (33 vs 25 %, violated in laser/SPDC + loophole-free 2015)
  is the real bar. Philip: topological shifts outside c -- not established (lattice holonomy changes hop by hop; time-dependent AB
  causal); viable form = a postulated global constraint on the canal, no-signalling. Prior work: 07-16 stage 1 (S = sqrt 2, P30 5/8),
  11-03 doc/dst_versus.md relay design + canal timing.
Bell chain (polar/polar.py, polar/clicks.py, relay/relay.py): wire grids reproduce 3-polarizer at wave level (middle grid x7);
threshold receivers: reserve in the receiving cycle -> clicks ~ amplitude (slope 0.52-0.59); reserve in a separate store -> clicks =
intensity (slope 1.0, any smooth context) = Born counts. Relay (first measurement re-orients canal to a / a-perp): S 2.828,
30 deg 0.750, 120 deg 0.250, no signalling -- ONLY if the canal has no orientation before (pre-oriented spread 20 -> B rate
0.89/0.60/0.50 with A's setting) and loss is not treated as a-perp (lattice grid law -> S 2.06 and signalling). Photoelectric
analogue (Philip): needs uptake in frequency-sized steps (h = offload quantum) + charging equilibrium; not built.
Physical canal (relay/canal.py): stiff orientation band, first take clamps its end: S rises 1.414 -> 2.824 with far-end delay /
settle time (crosses 2 at ~0.55), never above 2 sqrt 2, no signalling at ANY delay, loss-safe (no take, no clamp). Bar: settle
<= ~1e-4 D/c. 720 (spinor/belt.py, BCC ball of 3D orientations, core turned N x 360, outer held): with a bond-turn limit
(unbreakable band, finite stretch) 1 turn stays (energy ~ size), 2 turns relax to 0, at n 24/32/40; without the limit (tears)
everything relaxes. Spin 1/2 = band topology. Qudits paper (Quinta & Andre 2610.33160): entanglement classes = link classes.
Tube / mass (tube/survival.py smoke): uniform walk mass term locks L and R everywhere -> differently-wound seeds shred. Philip:
no mass term per se (mass = part of what makes structures preferred states); coupling = the structure's own cell-size gradient
(normal to it; a vortex carries one); same gradient: lensing (smooth, around and in), rebound/scattering (sharp), L<->R
conversion (inside). Parity needs a depleted but never-empty core (no tears). Coil parity: seeded coil even (Seifert framing),
turn parity lost on [111] through core zeros.
Cell-size gradient (step/step1d.py, gap1d.py, 1D L/R walk, impedance ~ cell size at each face): sharp x2 step reflects 0.111
(exact), width 1/4/16 cells -> 0.068 / 6e-4 / 2e-15, uniform vacuum 0; periodic modulation opens a Bragg gap (= massive Dirac
dispersion) with no mass term. Lensing (lens/lens.py, lattice field 80^3, mass as eps/mu medium): capacity + inertia together bend
x2.04-2.23 vs either alone, for 1/r, sectioned (linear core + 1/r) and linear-reach profiles alike (factor 2 = gamma, profile-free);
b-scaling separates profiles (1/r and sectioned alike outside the core; linear flat); absolute bending and 3D rebound unresolved.
Moat (12-13 swap rule, n 56, R 5/7/9): balls still evaporating at 300k -> not usable. Floor (moat/floor.py): held contracted core,
elastic springs -> no far cell-size field, neighbour-averaging count -> 1/r (converges first order on doubling) -- Philip: this is
near-tautological (both are theorems of the chosen rules); keep only as the framing "macro 1/r needs a shell-conserved scalar
count in the coarse rule". Philip: real structures span many orders of magnitude, discrete difference likely irreducible; toys
must be checked by doubling resolution; how a proton imposes its gradient may be unknowable, but GR corrections must come out in
the macro; the falloff is unknown (may be linear or sectioned); electron binding may involve the depletion gradient (EM-scale,
sign-bearing part cancels in neutral matter, same-sign part = gravity: my inference); a proton would be smaller if it could be
(held at a discrete floor).
NEXT (resume) FIRST: per-cell size with a discrete floor as one build serving both: (a) the walk's hop (L/ell gap; no uniform m;
checks: free at-c in uniform vacuum, reflection sharp vs smooth in 3D), (b) a held contracting object at its floor; then tube
survival (stochastic seeds: lockstep / linked odd / even, core floor, link parity). Moat rerun needs vapour pre-filled at
equilibrium (size flat >= 100k) before reading depth vs held amount. Lens: bigger box for absolute bending / 1/b, time-gated
reflection with a sharp gradient. Then: band as one structure for canal + spin (twist stiffness, sub-wavelength); Borromean canal test (3 parties, lose one
-> all separate); 720 in interference (carrier around a turned core, sign flip at 360); photoelectric receivers;
bound ring carrier around the toroid (Byers-Yang energy vs flux, persistent circulation, with back-reaction ->
diamagnetism from bound particles); wire-grid polarizers (3-grid cos^2 at wave level, then threshold receivers = Born click test);
Bell relay (11-03 design steps 1-3: detector, relay imprinted then rule-formed, joint CHSH / P30; global twist constraint,
no-signalling check); magnet domains with heat / bias cooling / flux closure; glow: geometric content spread (memoryless firing).
Parked as before: thermal Casimir, integer leapfrog survivor test, caustic knots, coarse wall law -> JeansCube Kirchhoff.
