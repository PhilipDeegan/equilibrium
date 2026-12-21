# 2026-12-17

Resume from agent.md item 1: 3D refraction trap, co/counter-rotation mix (code trap/gallery3d.py, copied from 12/16/gallery).

## Co/counter-rotation mix (128^3, K2, l14, --omega 0.216, T 4000; trap/mix_*.log)
rot | ring m=14 +/- (half 0 -> 1) | held t 4000 | in-core equator bin t 500 -> 4000
0    | 1.00 -> 1.01 | 0.785 | 0.556 -> 0.212
0.25 | 3.18 -> 3.16 | 0.773 | 0.548 -> 0.209
0.5  | 12.3 -> 11.9 | 0.747 | 0.532 -> 0.202
1    | 93 -> 78     | 0.701 | 0.504 -> 0.190
-> any co/counter balance is kept, none selected; polar spread independent of imbalance (grid-driven, see 12-16 256^3);
held drop with rot = approximate rotating seed (H from guessed omega), not physics. Linear trap: superposition keeps
whatever mix is seeded, so a preferred balance / axis strength (dipole) needs the content to act on its own profile
(agent.md item 2, self-made profile).

## Discussion: profile by trial and error against signposts (Philip: profile unknown, must give GR dilation + contraction)
- G-free signposts: tail shape 1/r with time + space halves (factor 2, PPN gamma 1); trapping (n r peak + dip); omega = mass
  ((n r)_edge = ell hbar/(m_p c)); r_p ~ 4 hbar/(m_p c) -> ell = 4 n_edge; mu_p/mu_N 2.793 (ring at c on r_p gives 4 ->
  ~70 % net circulation, speculative); pressure node ~0.6 fm, mass radius 0.55-0.75 fm < charge radius 0.84 fm (Burkert et
  al. 2018, model-dependent); n-p difference; SR contraction / dilation of a moving trap.
- Philip: avoid anything containing G (astrophysical error baked in when quantized): tail strength stays a free ratio.
- Proposed (awaiting go): 2D profile-family scan (tanh, r^-p p>1, Gaussian, linear near section + 1/r tail), scored on
  the G-free ratios; 3D only for survivors.

## Profile scan (scan/wkb.py, scan/scan.py; 2D radial WKB incl. matched-medium gradient terms, Gamow leak)
- WKB vs 2D Yee (tanh K1 rc40 w4 m2): omega l8/12/16/20 .1395/.1985/.2555/.3124 vs .1361/.1947/.2513/.3078; leak 2.2e-3 /
  3.3e-4 / 3.6e-5 / 3.6e-6 vs 1.7e-3 / 2.6e-4 / 4.0e-5 / (Yee floor 2.8e-5). Validated for ground modes, smooth edge.
- omega * r_rms ~ ell / n_edge. Radius signpost (mass radius 0.55-0.75 fm, charge 0.84 fm -> omega r 2.6-4.0, G-free) is
  met by every family (tanh, power, Gaussian, ramp) at high enough K and ell: not discriminating; leak alone neither.
- Added radial overtone vs Roper N(1440)/N = 1.535, Gamma/M ~0.24 (reading, not derivation: Roper decays by emission).
  scan_fine.npy (2484 cases, K 1-8, ell 3-16): in radius band, ground leak/period <1e-12 -> max overtone ratio 1.23;
  1e-12..1e-8 -> 1.68; 1e-8..1e-5 -> 1.61; >1e-5 -> 1.35. Ratio ~1.5 always comes with the overtone also locked (1e-6..1e-8
  per period); ground-only traps have a leaky ground (1e-5..1e-2). Shape family barely matters.
-> A lossless fixed profile cannot give "ground locked, excitations broad": breadth needs another channel (offload /
   emission) or a profile responding to its content (self-made profile). Shape-hunting on fixed profiles does not
   discriminate. Caveat: WKB, 2D; sharp edges and overtone identity need a Yee check.
- WKB overtones were WRONG for sharp edges (edge changes within a wavelength; "overtone" sat in a sliver outside the edge).
  New exact radial resonance solver scan/qnm.py (FD, complex-scaled outer region, generalized eigenproblem in omega^2,
  gradient terms exact): ell 12 omega .1952 Gamma 2.58e-4 vs Yee .1947 2.60e-4; ell 16 .2531 3.1e-5 vs .2513 4.0e-5.
  ladder.py lists all trapped states (tanh K3 w2 l11: 7 states x1 .. x2.32, leak/period 2e-9, 2e-7, 6e-6, 8e-5, 6e-4, 2e-3,
  7e-3).
- scan2.py (exact; 1008 cases, 133 in radius band): best state near x1.535 leaks <= 8e-4/period when ground < 1e-12;
  6-7e-3 when ground 1e-12..1e-5; leak growth per ladder step median 65x, max 490x; 3-7 long-lived states per trap.
  Roper-like (x1.5 at ~0.24, ground locked) needs ~1e15 over 50 % in omega. -> CONFIRMED: no fixed lossless profile gives
  one preferred state with broad excitations; requires self-action (content reshapes its barrier) or offload usable only
  by excited states.

## Self-made barrier (scan/scf.py, drift.py, start.py, pick_state.py; radial exact solver, SCF fixed point, not time stepping)
Response: dn = A rho_smooth(s 2)/Z (time-averaged energy density of the state), optionally capped dn = nmax tanh(./nmax)
(floor = index cap); imposed tanh core K0 3 faded to 0 over 20 iterations; ell 11; mix 0.3. Chosen form, not derived.
- No cap: self-traps above a content threshold (A >= 3; A 1-2 lost) but no fixed point: rings drift (out at low A) and
  excited starts collapse inward (A 8: state 1 rms 8.8, n 50) -> local response alone is scale-free / collapsing.
- Cap 3: nothing holds; cap 4-8: rings drift outward; cap 12 with A 16-40: drift ~0.
- Bug fixed: start test first reused rc for the state filter and the imposed core (all starts identical); content
  normalisation per start replaced by absolute Z 6.66e-4.
- Cap 12, absolute content: starts rc 50/60/75/90 -> same ring (rms 96.5, omega 0.0147, drift ~0, leak/period 4e-14);
  starts 30/40 collapse to the centre (lost). Radius vs content: A 12/24/48/96 -> rms 72.5/96.5/132/183 (~A^0.45, area ~
  content: bag at the floor), omega*rms 1.48/1.42/1.39/1.37 (omega ~ 1/size). Cap 8/12/16 -> rms 136/96.5/80.
- Excited starts (rc 60, A 24): state 1 collapses to the centre, state 2 leaks away (g/w 2-4e-2): only the ground ring is
  kept -> one preferred state, excitations not kept (nucleon-like pattern the fixed profiles could not give).
- Open: collapse branch (real discrete floor should stop it; index cap does not); omega*r 1.4 vs signpost 2.6-4 (ell vs
  cap, ell ~ 4 n_edge); time-stepped check in Yee with the response live; derive the response form instead of choosing it.

## Live response in 2D Yee (scan/live2d.py, logs scan/live/*.log; A 12, cap 12, ell 11, rotating seed, tau 3000)
- Frozen control (SCF profile + SCF ring): energy 0.998 at t 60000, rms 71.4 fixed, omega 0.0203 vs radial 0.0204 -> the
  radial fixed point transfers to 2D exactly.
- Live (index follows averaged content, no energy of its own): energy NOT conserved (rises x1.2-5 then crashes; SCF seed
  1.67 at t 20000 -> 0.009 at t 40000); azimuthal spread of dn grows 0 -> 1-3.5 (ring breaks into lumps; cf. azimuthal
  modulational instability of vortex solitons in self-focusing media, Firth & Skryabin PRL 1997; two-component / vector
  vortex solitons are a known stabiliser -> fits Philip's two components, lead only). Core starts drift to rms 64-94,
  unreadable given the energy error.
-> Live test inconclusive. Needs a response with its own energy (deformation stores energy; field + deformation
   conserved) = a substrate stiffness rule; choose deliberately, not ad hoc.

## Discussion: pair creation as constraint (Philip: if photons became protons easily there would be no visible light)
- Threshold per quantum not per amount (e+e- 1.022 MeV, p pbar 1.877 GeV; visible light 1e6-1e9 below; Euler-Heisenberg only
  near Schwinger field); partner required (Bethe-Heitler nucleus, Breit-Wheeler STAR 2021, SLAC E144 1997); opposite pairs.
  -> my content-amount response is too permissive (weak content -> big slow ring, any frequency). Rule must respond to local
  drive above an activation level, need opposite flows to meet, and pass light untouched.
- Philip: momentum is an expression of energy (directed flow), a product, not a quantity (memory saved). Partner = cancel
  directed flow; in the walk speed = L-R share, rest = balance.
## Head-on test in the 1D walk (headon/headon1d.py; lossless for any response)
cell size from turning share Re(L R*) (zero for one-directional content -> single packet passes by construction), activation
threshold, floor |zeta| <= 2, coupling theta = |grad zeta|/2, optional slow relaxation tau. lam 4-64, N 1-64, tau 0-5000:
held at the meeting point 0.000 for single and head-on, norm exact. Overlap writes lambda/2 layers (own mirror) but content
moves at 1 cell/tick and leaves; slow relaxation leaves an empty mirror. -> locking needs content to slow where it builds
structure (frequency pulled into its own gap; gap-soliton picture) -> the walk needs a resting share (agent.md item 3).

## Walk with a resting share (headon/rest1d.py; 1D TLM shunt node + stub, normalised stub amplitude -> lossless for any y)
n^2 = 1 + min(cap 15, alpha 200 ((D - th 0.002)+ + |s|^2)), D = balanced moving share (zero for one direction); resting
content always counts (else stubs below threshold decouple and strand content; fixed). Bug fixed: port wiring swapped.
- Single packet passes (held 0) at all lam / N; energy exact to 1e-12.
- Head-on: amount threshold N >= 32-64 (per packet, sigma 3 lam) -> gathers at the cap (n 4), held 0.63-0.76 at +500,
  0.15-0.41 at +2000, 0 at +8000: transient slowing, no lock. Longer lam gathers more easily (wrong way vs pair creation).
-> 1D refraction cannot trap (no turning; n r peak needs ell); 1D lock only via Bragg. Next: 2D TLM head-on (two beams):
   does the collision leave an opposite-circulation pair of trapped rings? Frequency threshold needs content counted in
   quanta (energy = count x frequency; h as offload quantum) = separate rule decision.

## 2D head-on, resting-share TLM (headon/rest2d.py, logs headon/r2/*.log; lam 16, beams 2 lam long / wide, lossless node)
Setup fixes: beams started inside the sponge and wrapped (weak sponge) -> lam 16, sponge 40 at 0.15; single beam crosses cleanly.
N 256 head-on: within r<64 0.17 at t 500 (index at cap n 4, rest 0.18) -> 0.005 at t 1000; offset 16: 0.14 -> 0.004;
N 16 / 64: <= 0.03 transient; single beam N 256 passes. No lock: collision gives a transient high-index blob with ~no
circulation; refraction holds content only with circulation (ell) around an n r peak.
-> Next: live self-made ring in 2D TLM (energy exact): rotating ell seed in an imposed core, fade the core; if it holds,
   the open step is how circulation arises in a collision (pair creation).

## Live self-made ring in lossless 2D TLM (headon/ring2d.py, logs headon/ring/*.log)
- BUG: 2D node had N/S outputs swapped (y-waves reflected): earlier 2D head-on results INVALID (rerun below). Found via a
  slab guide test (x 0.99, y 0.005, diagonal 0.016 -> after fix all guide). Seed fixes: drive at omega 1.25 ell c/(n rc)
  for 120 ticks (broadband kick), sponge beyond the barrier (grid 380).
- Fixed core control (n 3, rc 40): ell 20 held 0.9985 at t 8000, ell 11 0.983, sense kept.
- Live (index from content, alpha 100-1000, cap 8-15, src e or D, ell 11/20; core faded over 3000): self index builds
  to the cap within ~250 ticks and holds while the core is there (held 1.00, energy 1.00 +-1 %), ring drifts out (rms
  35 -> 40); once the core is below ~1/3 the ring breaks azimuthally (sd of index around the ring 0.3 -> 6) into lumps
  that leak (held 0.56 at core 0, 0.001 by t 3750). = azimuthal modulational instability (Firth & Skryabin 1997), now in a
  conservative system. -> single-component self ring unstable; two components (vector vortex) = known stabiliser, next.
## 2D head-on rerun with fixed node (headon/r2)
N 64/256/1024 straight and offset: centre held <= 0.28 at t 500 -> ~0.01 at t 3000; single N 1024 beam ALSO gathers (n at
cap): a finite beam has transverse back-and-forth content, so the balanced-share rule fails "light passes" at high amount.
Scattered capped lumps remain on the grid (0.26-0.41 of content) away from the centre: not examined.

## Two-component ring (headon/ring2c.py, logs headon/ring2c/*.log): components share one self-made index only
Fixed-core control 20,-20: held 0.999 at t 2000, opposite sense kept. Live (alpha 1000, core faded over 3000), held:
| case | t 2000 | t 3000 | t 4000 | t 6000 |
| single ell 20 | 0.997 | 0.559 | 0.000 | 0 |
| co 20,20 | identical to single (equal sense = one field) | | | |
| counter 20,-20 | 0.909 | 0.181 | 0.000 | 0 |
| ring+core 20,0 | ring 0.999 / core 0.012 (core component never held) | ring 0.909 | 0 | 0 |
| counter 11,-11 | 0.991 | 0.964 | 0.648 | 0 |
All break azimuthally (sd of index around the ring rises to ~5-6) and leak; only coupling through the shared index, no
cross-coupling between components. Lower ell lasts longer.
Response reach (smoothing sm 6/12/24/40, ell 20): sm 6 breaks sooner; sm >= 12 builds the index outside the content
(peak r 78-164) and never holds. Reach does not stabilise it.
Philip (12-17): of dipole vs spheromak one is stable, the other decays to it; and in an ambient background the spheromak
may not decay at all without a kick. -> empty sponge box is the wrong context to judge decay; next test: ambient
background (randomised, several seeds), both forms in it, kick the metastable one.

## Ambient background, closed periodic box (headon/ring2c.py --sponge 0 --amb A --seed s; logs headon/amb/)
Random ambient content (A x ring content, white phases) + live self ring, core faded over 3000; energy exact (+-0.5 %).
held (hold region area share ~0.07 = uniform): c11 no amb 0.96/0.63/0.11 at t 3000/4000/12000; c11 amb 0.5: 0.97/0.55/0.04;
c11 amb 2 (seeds 1,2): 0.94-0.95/0.27-0.37/0.07-0.09; c20 amb 2: 0.05 at 3000; single 20 amb 2: 0.09 at 3000. All end uniform.
Ambient seeds the azimuthal breakup slightly sooner; it does not confine. Reason: response = content raises index
(uniform ambient = near uniform rescale), no pressure term -> nothing outside pushes back (virial: isolated
self-contained structure needs an external stress). Missing piece = floor stiffness / pressure rule (still unchosen).
Spheromak theory with a floor (discussed 12-17): virial needs outside stress; Taylor relaxation keeps helicity, floor
caps scale; helicity as a count -> relaxation in steps with an activation barrier (metastable until kicked); spheromak ->
dipole needs helicity to leave (emitted handed carrier). 2D scalar rings carry no helicity -> 3D bond/loop lattice needed.

## Pressure rule (Philip: test first): resp = alpha rho (1 - rho/rf) (index falls past floor density rf) — headon/press/
held t 3000/4000/6000 (azim sd of index at t 3000): c11 rf .02: 0.33/0.04/0 (0.00, ring radius 44->55->63);
c11 rf .04: 0.96/0.003/0 (0.11); c11 rf .08: 0.995/0.77/0 (0.04, lumps return 3.8 at 4000); s11 rf .04: 0.36/0/0 (1.9);
c20 rf .04: 0.66/0.21/0 (2.5); c11 rf .04 y0 2: 0.64/0.01/0 (0.06).
-> internal pushback STOPS azimuthal breakup but the ring then expands radially and leaks: pressure from inside only,
nothing outside pushes back (virial). Uniform base index (y0) exerts no force. Counter pairs outlast single at same rf.
Needed: a stress carried by the surroundings (dynamic band field outside the content, stretch energy growing with the
displacement), not a local content->index response.

## Band field with own tension (ring2c.py --band 1 --cb --xi; u_tt = cb^2 lap u - (cb/xi)^2 (u - f(rho)); index = u) — headon/band/
Caveat: band energy not exchanged with content (node conserves content energy for any index); band E reported apart.
held t 3000/4000/6000, index peak r at 2000/3000/4000: c11 xi3 rf.04: 0.96/0.71/0, 37/43/49; c11 xi6: 0.64/0.04/0, 38/48/62;
c11 xi12: 0.0001 (index spreads to r ~98); xi6 cb .15: same as xi6; s11 xi6: 0.57/0.0002; c11 xi6 no rf: 0.92/0.44/0.
-> band stops azimuthal breakup in all (sd <= 0.3, even without rf); every ring drifts radially outward and leaks
(index follows content: no radius-fixing force). Shorter reach holds longer; band speed irrelevant.
Possible reason: seed radius is not the self-selected radius for this ell/content (SCF: radius ~ sqrt content). Next:
seed at the SCF-predicted radius, bigger box, and see whether the drift stops.

## Radius check (radius/scfband.py: radial exact resonances + band rule u - xi^2 lap u = f(rho), SCF, ell 11, N 64)
No fixed point: peak radius grows with iterations from every start. rf .04 xi 3: 41/50/62/lost at 10/30/60/120 iters;
rf 0 xi 3: 44 -> 56 (30 -> 90); xi 10: no trapped state; deep index (cap 150 in n^2, n ~12): 36 -> 59 -> 79 (200, 400
iters), start 80 -> 95 -> 110. omega falls as radius grows (omega r ~ const). 12-16 "drift ~0" (scan/scf.py cap 12)
likely the same slow drift at too few iterations (not rechecked).
-> local response: rotating ring has no self-selected radius; mode leans on the outer side of its own index ring, index
follows, ring creeps out. Content energy is frequency-independent here, so expansion is free. Candidate fix: content
counted in quanta (energy = count x frequency) -> fixed count + energy pins omega, hence radius. Same item pair-creation
threshold needs.

## Content in quanta (headon/ringq.py, logs headon/quanta/): count-keeping stub + band with energy exchange
Rule: stub (resting share) keeps its charge q = y s when the index changes -> stub energy q^2/y changes; band takes it
(m u_tt = m(cb^2 lap u - kappa u) + force from -dE/du). Energy incl. band, sponge loss, core-fade work: within ~0.5-1 % with
the core fixed.
- First version (index = 4(core + y0 + u)): stronger coupling blew up. Trace: band overshoots negative, index -> clip,
  stub energy q^2/y diverges. Slower band only delayed it -> rule singularity, not step size (Philip: halving dt ~
  refinement; here refining would not cure it). Fix = floor in the rule: index = 4(core + y0 + softplus(u)) >= 4 y0.
- Floored, live, core faded over 3000 (c11 unless noted), held t 2000: cb .4: 0.32 (band weak, E 0.01) then 0;
  cb .15: 0.33 then 0; cb .1/.07, xi 6, s11: <= 0.001. Strong band takes 0.42-0.52 of the content energy and rings over
  the whole box (u +-4..14); content scattered out. Energy 3-6 %.
- FLAW: band has no sponge (periodic roll), its waves never leave -> permanent ringing. Next: sponge the band (band waves
  leave = offload), then judge radius pinning; then 2x refinement on whatever holds.

## Closed box, 2x structure on 3x grid (Philip: refine + boundary further out; sponges are artifacts) — headon/scaled/
ringq.py --scale S (lengths, times x S, content x S^2) --sponge 0 --bsponge 0 (nothing leaves). S2 n 1140 vs S1 n 570.
- Strong band (cb .15/.1, counter and single): S2 held 0.003-0.04 already at t 2000 (core 0.67) -- same early loss as S1:
  band-driven ejection is resolution-independent. Killed at t 4000-10000 (settled; ~4 h ETA otherwise).
- Weak band cb .4: S2 held 0.93/0.42 at t 2000/4000 (core 0.67/0.33); S1 (n 570, closed) held 0.04 at the end = uniform
  spread. S2 cb .4 left running.
- Energy balance degrades with strong band: total-E0-work +0.11..+0.24 (S2 cb .15 single by t 10000); weak band 1-4 %.
  Leapfrog with nonlinear force is not exact -> need a symplectic/exact coupling before trusting strong-band runs.
Philip (12-17): deformation depends on context (vacuum vs dense media) -> emulate an ion trap with imposed fields (broad
weak well, permanent) so the internals self-form; "there is no such thing as a closed box" (sponges are artifacts too),
likely tied to QED renormalization: bare quantities depend on UV (cell/floor) and IR (box/boundary) cutoffs. Protocol:
report only quantities stable across resolution, box size and boundary type.

## Imposed broad trap (ion-trap emulation, ringq.py --trapK --trapR; parabolic index dome, permanent) — headon/trap/
cb .4, c11, core faded over 3000; held at core 0.33 (t 2000) -> 0 by t 3000 in ALL: K .5 R120 0.13; K1 R80/120/180
0.11/0.05/0.03; K2 R120 0.006; K1 R120 frozen band 0.048 (= live 0.048). Deeper trap loses sooner: dome raises the index
outside the ring, weakening the ring's own edge contrast; content leaks into the dome then out. A content-acting well is
not an ion trap: an ion trap acts on the body as a whole (net charge) -> emulate by acting on the structure (band
pattern / centroid), not the waves. Frozen = live at cb .4: no "virtual" correction at weak coupling.
Scaled S2 cb .4 (closed): held 0.032/0.018 at t 6000/8000 (core 0) -> same as S1, no lock at either resolution.

## Exact band coupling (ringq.py now discrete-gradient / AVF step for band (u, p), implicit, fixed point; old leapfrog
kept as ringq_leapfrog.py) — headon/exact/
Energy content + band + sponge loss - core work: exact to ~1e-14 (solver resid <= 1e-9); ~4x slower per tick.
held t 1000/2000/3000 (core .67/.33/0): cb .4: 0.95/0.32/0; cb .15: 0.86/0.33/0 (ring r 35 -> 54 at 2000); cb .1:
0.74/0.001/0; cb .15 frozen band: 0.95/0.30/0; single cb .15 = counter. Core kept (no fade), cb .15 live: 0.84/0.85/0.81
-> 0.78 at 8000 (slow loss; band waves carry 0.17 to the sponge).
-> exact energy does not change the picture: no lock without the core; strong band pushes the ring outward and
radiates. Frozen vs live ("virtual" correction): live dressing costs held content early (0.86 vs 0.95 at t 1000) as band
waves leaving, no binding gain.

## Structure-acting trap (ringq.py --strapK k --trapR R: band stiffness + k (cb/xi)^2 (R/Rt)^2; acts on the band, not the
content index) — headon/strap/, cb .15 unless noted, exact coupling
held at core .33 (t 2000), ring r: none 0.33 r 54; k3 R60 0.70 r 38; k10 R60 0.45 r 36; k30 R60 0.34; k10 R120 0.77 r 38;
k10 R60 cb .1 0.83 r 37; single = counter. All 0 once the core is gone.
-> acting on the structure pins the radius (no outward drift) and doubles held during the fade, but the self index stays
shallow (u ~1-3 vs core 8): too weak to hold ell 11 alone; stiffer trap = shallower band. Next: content threshold sweep
(N x2/x4/x8) in k10 R60 cb .1, and lower ell.

## Content threshold / low ell in structure trap (k10 R60 cb .1) — headon/thresh/
held at core .33 / after core gone; self index u max: N x2: 0.91 / 0.0001, u 6.2; x4: 0.78 / 0.0006, u 7-8.5; x8: 0.58
(breaking) / 0.008, u 13.6 (> core 8); ell 5: 0.004 (u 1), ell 5 x4: 0.011, ell 3: 0.001. All lost after the core;
ring collapses toward the centre (r 0-6). Depth alone is not it: the self index sits ON the ring, no raised interior.
Philip (12-17): the gradient profile follows the flux tube and extends radially both ways; outward falls off, inward
contributions SUM (converge on the axis) -> a ring could build its own core. Our band reach (3-6) << ring radius (36)
so nothing sums at the centre. Test: long reach xi 20/40/80 with band mass m ~ xi^2 (same total response per source,
spread wider) in the structure trap — headon/reach/ (running at end of day).
Long reach result (reach/, strap k10 R60 cb .1, m ~ xi^2): held at core .33 / after: xi 20 0.37/0 (u max 1.95 AT r 0:
inward summing seen), xi 40 0.27/0 (u .46), xi 80 0.27/0 (u .5 -> .1), xi 40 no trap 0.06/0, single = counter.
-> summing to the centre appears (xi 20) but fixed total response spread wide is too shallow (u 1-2 vs core 8).
Next: long reach x content x8 (short reach x8 reached u 13.6); then directional (in-long / out-short) rule.

## Long reach x content (headon/reachN/, strap k10 R60 cb .1, m ~ xi^2), held core .67/.33/after:
xi 10 N512 0.76/0.68/0.005; xi 20 N512 0.66/0.25 (ring out to r 53)/0; xi 40 N512 0.85/0.08/0; xi 20, 40 N2048 0.03/0.003-
0.006/0 (band swings +-14..22, ring thrown out r 62-82 while core still there); single = counter.
Late centre peak (u 6-25 at r 0) after content gone = band's own standing mode in the structure trap, not a held core.
Energy exact (< 2e-14). -> 2D response family exhausted (strength, reach, speed, floor, pressure, coupling, trap, content,
ell all fail the same way: help while core present, never replace it). Directional rule untried (risks imposing the
core via "inward"). Recommend 3D bond/loop lattice with helicity as a linking count.

## 3D linking step 1 (link3d/link3d.py; 12-07 Kelvin lattice photon: E on 8 bonds, B on 24 plaquettes, periodic 48^3)
Seed from a bond vector potential (B = C A exactly, check 1e-14): tube R 8 w 2.5, toroidal part (A_z = G, B along the tube)
+ poloidal part (A_phi, loops around the tube). Diagnostics: staggered energy (exact 1.000000), magnetic helicity
sum A.B from per-cell reconstructed vectors (bonds: sum l A / 2, plaquettes: sum Area B / 3; tensors 2 I, 3 I).
- linked (tor 1, pol 1): H0/E0 +0.439; mirror (pol -1): -0.439; toroidal only / poloidal only: 0 (stays 0). Machinery OK.
- Linear vacuum (as expected, Ranada-knot-like): all seeds spread at c (rms r 10.7 -> 23.5 by t 20, tube share 0.015);
  magnetic helicity of the linked seed falls to ~0.42-0.50 (exchange with the electric part). Linking alone holds nothing.
- Note: toroidal amplitude 1 carries only ~4 % of the energy of poloidal 1 -> balance energies in step 2.
Next (step 2): self-response on the lattice (count-keeping bond capacity from local content + band, floor, exact energy),
linked vs unlinked vs mirror at equal energy; does linking change persistence / need a kick to change.

## 3D step 2: self-response on the Kelvin lattice (link3d/live3d.py, logs link3d/live/), 64^3 periodic, no sponge
Rule: D on bonds, eps_b = 1 + s softplus(u_site); count-keeping (D fixed when eps changes); band u per site with exact
discrete-gradient exchange; leapfrog field. Energy 0.5-3 % (staggered measure), no drift. Seed: magnetic only (not a mode).
Tube share t 25 -> 200, m 1 / .3 / .1: linked (= mirror exactly) .08->.015 / .10->.023 / .12->.041; toroidal only
.06->.018 / .07->.032 / .09->.050; poloidal only .08->.011 / .14->.019 / .23->.039. All fill the box (rms r 32-35).
Band builds a centre peak (eps up to 16 at r ~0, inward summing appears in 3D) and holds up to 66 % of the energy, but not
the content. Linked seed keeps helicity 0.2-0.6 E0 while spreading (Ranada-like): linking conserved, structure not.
-> no persistence from linking with an electric-content response. Next candidates: (1) response to B (loop inertia,
mu side) -- the linked structure lives in the loops; (2) seed a mode (D and B together) instead of magnetic only.

## 3D with loop-inertia response (live3d.py --sB: mu_p = 1 + sB softplus(u), B kept when mu changes; --dseed D+B seed;
old D-only version = live3d_D.py) — link3d/liveB/, 64^3, m .3, sB 1, s 1
Tube share t 25/50/200: linked (= mirror) .63/.04/.040 (helicity kept ~1.0-1.1 E0); linked D+B .48/.05/.045; toroidal
.65/.02/.035; poloidal .57/.09/.054; poloidal D+B .39/.11/.063; linked frozen .09/.0002/.032. Energy 1-3 % (staggered).
-> B response delays spreading ~7x early (band takes ~60 % of energy) but all disperse by t 50; linking gives no extra hold.
Reading: local content-driven index response does not hold a tube in 3D either; linking survives only as a conserved
integral of a field that passes through itself. Missing: a cost for changing linking at the floor scale = carriers
that hold flux (reconnection barrier), as in the 12-16 reconnection discussion.

## Flux carriers, imposed (link3d/carrier3d.py, logs link3d/carrier/): cold collisionless carriers dJ/dt = wp2 E (wp2 1,
skin depth ~1.2 = floor scale), J = 0 at start (carriers must catch the flux), 64^3 periodic, lossless (energy 0.5 %)
region share t 25 -> 200: ball: linked .60 -> .55, toroidal .71 -> .66, poloidal .49 -> .44; torus-shaped carriers: linked
.45 -> .48, toroidal .54 -> .57, poloidal .37 -> .40. Flat after the first spill; held content rings (E and carrier
energy ~0.2 each). Kick at t 100 (+2.7 % energy): no change of state, helicity unchanged, no handed emission.
-> imposed carriers hold ANY flux (frozen flux), linking irrelevant: the 3D counterpart of the imposed core. Linking can
only matter if carriers are content-made and can fail locally (unlinked unwinds through a weak spot, linked needs a
reconnection event). Next: carriers from local content with a floor and a threshold.

## Content-made carriers (live3d.py --sJ --wpmin --uth: wp2 = floor + sJ softplus(u - uth), J kept when wp2 changes, exact
band exchange; s 0, sB 0) — link3d/liveJ/, 64^3, uth 3 (background wp2 ~0.1)
tube share t 25 -> 200, m .3 / .1: linked .08 -> .08 / .05 -> .07; toroidal .12 -> .10 / .09 -> .09; poloidal .014 -> .019 /
.007 -> .019; linked frozen (background only) .09 -> .07. sJ 4 m .1: overflow (current-carrier runaway; invalid).
Energy 0.4 %. -> self-made carriers no better than background: carriers fade as content spreads, stronger feedback runs away.
Linking conserved, never selected. 3D line PARKED. Day pattern (2D and 3D): imposed holders hold anything; every
content-made replacement fades or runs away. Missing: a structure cheaper than its spread content (true bound state below
a threshold) -> points back to the discrete layer rather than more coarse response forms.

## Handover summary (moved from agent.md, 2026-12-21)
## A-14. 2026-12-17 (exp/2026/12/17/status.md; code trap/, scan/, headon/)
- Co/counter mix: linear trap keeps any seeded balance, selects none -> selection needs self-action.
- Signposts G-free only (Philip: G-laden numbers bake astrophysical error in). Exact radial resonance solver scan/qnm.py
  (matches Yee); fixed lossless profiles of any shape give a ladder of 3-7 long-lived states, leak growing ~65x per step:
  no "one locked ground + broad excitations" (Roper) -> needs self-action or offload.
- Radial SCF self-made profile (capped local response): one selected ring per content amount (start-independent, area ~
  content, omega ~ 1/size), excited starts not kept. But live tests: Yee non-conservative (runaway); lossless 2D TLM with
  resting stub (headon/ring2d.py): self index holds while an imposed core helps, then the ring breaks azimuthally
  (modulational instability) and leaks -> single component insufficient.
- Pair creation (Philip): threshold per quantum, partner needed, momentum = expression of energy (directed flow). 1D/2D
  head-on in the resting-share walk: transient gathering only, no lock; single strong finite beams also self-act.

- Later 12-17: two components sharing one index (headon/ring2c.py): still break; counter pairs outlast single. Ambient
  background (closed box): no confinement. Pressure rule (index falls past floor density): stops azimuthal breakup but
  the ring expands outward and leaks (inside-only pushback; virial says outside must push).

- Late 12-17 (all in status.md): band field (own tension) stops azimuthal breakup but rings creep outward; radial SCF has
  no fixed radius for a local response. Count-keeping stub + band (headon/ringq.py): needs a floor in the rule (unfloored
  = singular); band coupling now EXACT (discrete-gradient step, energy to 1e-14; old leapfrog = ringq_leapfrog.py).
  2x structure on 3x grid (closed): strong-band ejection resolution-independent. Content-acting broad trap: worse.
  Structure-acting trap (band stiffer far out, --strapK/--trapR): pins radius, doubles held during core fade, but self
  index too shallow (u 1-3 vs core 8) -> lost once core gone. Threshold sweep (headon/thresh/) at end of day.
- Philip 12-17: spheromak vs dipole: one stable, other decays to it; in ambient a spheromak may need a kick; no closed box
  (sponges also artifacts) ~ QED renormalization (report only resolution/box/boundary-stable quantities); virtual photons =
  bookkeeping of error or unaccounted feedback (test: frozen vs live band); deformation is context-dependent -> imposed
  trap fields OK; demanding runs are fine if they pin things down.

1. Threshold (headon/thresh/): more content deepens the self index (x8: u 13.6 > core 8) but all lost after the core,
   ring collapses inward: index sits ON the ring, no raised interior. Philip: profile follows the tube both ways, outward
   falls off, inward SUMS -> self-made core. Long reach (headon/reach/, xi 20/40/80, m ~ xi^2): inward peak at r 0 seen
   (xi 20) but too shallow (u 1-2). Long reach x content x8/x32 (headon/reachN/): worse (strong
   response ejects content; late centre peak = band's own standing mode). 2D response family judged exhausted.
   Directional rule (inward long, outward short) untried; risks imposing the core. -> go to item 2 (3D linking).
