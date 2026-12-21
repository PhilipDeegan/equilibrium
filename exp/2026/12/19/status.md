# 2026-12-19

Resume of 12-18 item 0 (photon as a cycling pressure system; code exp/2026/12/18/relax/mover3d.py; logs here in runs/).
Launched: (a) long path m 72, dist 60, a +2, v 1.5, swirl +1, s 1 -- does the self-made grown channel refocus into a chain?
(d) spacing vs strength with the link (m 48, dist 30, a +2, v 1.5, s .5 / 1 / 2; s 1 = 12-18 link/a2_v1.5.log).

## (d) strength with the size->time link (uniform net, a +2, v 1.5, swirl +1, m 48, 30 spacings; runs/str_*.log, s 1 from 12-18)
strength | trail volume change | squeeze sign pattern along the trail | full-cycle spacing
0.5 | +4.5e-3 | ---------------++++++++++++  (one change, no repeat) | --
1   | +1.8e-2 | ---++----------++++++++++++  | 12
2   | +4.5e-2 | ----++++---++-+++++++-++++-  (repeats) | 6.3
-> growth along the path rises ~ strength^2; a stronger swirl makes its own repeating pattern with SHORTER spacing, with no imposed
column (self-made edge). Planck direction again. Rough (few zero crossings), energy within 2-3 % of drive work.
## (b) matched impedance (volume stiffness / (1 + a e) with the inertia link; runs/match_a2_s1.0.log), s 1
trail +1.9e-2 (same as unmatched +1.8e-2); pattern ---++--------+-+++++++++++-, spacing 9.2 (vs 12 unmatched); energy +1 %.
Matching does not remove the effect; slightly more structure.
(a) long path m 72, 60 spacings: running, estimate ~2-2.5 h from 10:22.
Philip: photons might actually cause minor cell COMPRESSION, and the diamond is just a redirection / recovery. -> consistent with
the runs: the cells AT the swirl are compressed in every case (-0.10 to -0.30), and the grown stretch behind appears only with the
size->time link = an overshooting recovery that lingers because grown cells are slower. Caveat: the drive's inward push imposes the
compression. Test: same swirl with no push (swirl only) and with an outward push -> does the repeating recovery need compression?
Philip: (compression + recovery) would be most consistent, even if hard to consider. -> one sign for all structures: protons and
photons both compress cells (photon minor); the grown stretch / diamond is the context's redirection and recovery, not a second
kind of action. Removes yesterday's open "why does a photon grow cells and a proton shrink them" (12-18 reading 1 becomes: motion
changes the recovery pattern, not the sign of the structure's own effect).
Philip: if one cell compresses, it makes the adjacent cells larger. -> exact in the net: the periodic box keeps total volume, so the
cells' volume changes sum to zero; the compression at the swirl (-0.1 to -0.3 over a few cells) must be paid by enlargement
somewhere. The size->time link decides WHERE: with bigger cells slower the enlargement lingers along the path (trail +1.8e-2);
without it the trail also shrinks (-1.2e-2) and the enlargement spreads off the path. Next measurement: radial profile of volume
change around the path (on-path vs shell vs far) to see where the compensating enlargement sits in each case.
Philip: how this applies to radio waves is unclear, but even they need a full period to cohere. -> the unit is one full
compression + recovery cycle; less than a period is not yet a wave. In the link runs the weak swirl (s .5) completes no full cycle
in 30 spacings, s 1 one (spacing 12), s 2 several (6.3): a coherence threshold, and weaker -> longer period (radio end), stronger
-> shorter (gamma end). Spacing ~ 1/strength (12 -> 6.3 for x2), but drive work rises only ~x3 per x2 strength, so spacing ~
work^-0.55, not E ~ 1/lambda yet; needs more strengths (and a longer path for the weak end, where one period exceeds 30 spacings).
Philip: local flux buildup leading to cell compression would be generally consistent across structures. -> the compression should
come from carried flux, not an imposed push. Note on sign: in the 12-18 two-pattern net (live2d) the flux energy is Phi^2 / (2A),
which pushes cells to GROW where flux sits (magnetic-pressure sign); flux-driven compression needs the opposite sign coupling
(pinch-like: flux pulling its cells in, e.g. energy rising with area at fixed flux count, or tension along the flux). Candidate
test: two-pattern 3D net (cell positions + face flux counts) with a compressing flux-size coupling; carry a swirl of flux (no
imposed push) and look for (i) compression where flux builds, (ii) neighbour enlargement + recovery pattern, (iii) spacing vs
flux amount.
Philip: and it should even out in terms of time dilation. -> with the linear link (time cost 1 + a x size change) and total volume
fixed, the summed time cost over all cells is unchanged to first order (compression's faster ticks paid by the neighbours' slower
ones); only a second-order residue and its placement remain. Locally it does not even out (the swirl's cells tick fast, the trail
slow). Check to add: total sum (M - 1) over the box (expect ~0 at first order, residue ~ e^2) and its split core / trail / far.
Push test (runs/push0_a2.log, pushout_a2.log; a +2, v 1.5, swirl +1, s 1):
push | cells at the swirl | trail | squeeze pattern | spacing
inward (12-18) | -0.196 | +1.78e-2 | ---++----------++++++++++++ | 12
none (swirl only) | +1.4e-4 | +3.0e-3 | ---++-----------+++++++++++ | 13
outward | +0.218 | +1.20e-2 | ++-++--------++++++++++++++ | 7.3
-> the grown trail and the long recovery shape appear WITHOUT compression (swirl + motion + link alone, ~6x weaker); a radial
disturbance of either sign strengthens it (inward x6, outward x4). So in this coarse model the recovery pattern does not need
compression; compression is the strongest driver. Consistent with Philip's reading (compression -> recovery) but not exclusive.

## (a) long path (runs/long_m72_a2.log; m 72, 60 spacings, a +2, v 1.5, swirl +1, inward push s 1)
Squeeze along the trail: ---+++-----------------++++++++--+-++-+-++-++-++-++-+++-+ ; amplitude decays steadily with distance
(.18 at 2.5 behind, .034 at 6.5, .015 at 10.5, .005 at 26.5, .0018 at 30.5, <1e-3 beyond 34). The far part (35-60 behind) alternates
every ~2-3 spacings at 1e-4..7e-4: the start-up region / lattice-scale ringing, not a chain. Trail +1.2e-2 (vs +1.8e-2 at m 48:
longer averaging over the decayed part). Energy +1.6 %.
-> the self-made grown channel does NOT refocus into a sustained chain over 60 spacings: one compression, one recovery
overshoot, a slow grown stretch, then decay. The column (imposed edge, 12-18) repeated; the self-made edge is too weak at s 1
(s 2 repeated within 30 spacings -> next: s 2 on the long path).

## Flux-driven compression (mover3d --flux kappa, --push 0): carried content n (gaussian, width 1.5, moving with the swirl) on the
tets with energy kappa n^2 V/V0 (content pulls its cells in; pinch sign). No imposed push. Content handover is accounted as work.
Smoke (m 24, 12 spacings, a +2, swirl +1): kappa .02 / .05 / .1 -> cells at the swirl -0.010 / -0.030 / -0.053 (minor compression
from the content itself), trail +6.7e-3 / +1.1e-2 / +1.3e-2 (neighbours enlarge and linger), energy within 0.03-1.3 %.
TIME COST (Philip "should even out"): total sum (M-1) over the box = +3e-12 (round-off zero) in every run; split e.g. kappa .1:
swirl -8.0, trail +9.7, rest -1.7. Evens out exactly in total (linear link + fixed total volume), redistributed locally.
Running: m 48 kappa .1, .2, and .2 without swirl (runs/flux*.log); long path s 2 (runs/long_m72_a2_s2.log).
Philip: a signpost is probably energy-density equivalence to a per-proton GR time-dilation quantization. -> each proton adds a
fixed dilation G m_p/(r c^2) (1.47e-39 at r_p; 1.24e-54 at 1 m); a photon of energy E would count as E/(m_p c^2) proton-equivalents
(1 GHz radio 4.4e-15, 2 eV visible 2.1e-9, 1 MeV gamma 1.1e-3). Tension with the net: there the total time cost cancels at first
order (fixed total volume), but GR dilation does not cancel. So in the net the GR-like part can only be the second-order residue
(~ e^2, i.e. ~ energy density) or a change in total volume (band stretch / open context). Test: residue sum(M-1) at second order
vs kappa (and vs drive energy) -> does it scale with energy (linear) = signpost; needs nonlinear link M = 1 + a e + a2 e^2 or
volume not fixed.
Philip: we say photons have no mass, but we can still convert them to eV like protons. -> "no mass" = no REST mass (cannot be held
in place). The energy still gravitates in GR (light in a mirrored box adds weight E/c^2; two photons going opposite ways have
invariant mass 2E/c^2). Signpost detail: for radiation, pressure gravitates too (active density rho + 3p/c^2 = 2 rho for isotropic
light; Tolman), and light passing a mass bends twice as much as a slow body: a factor 2 for moving content. In the net: held swirl
= rest (compresses, its own cells pay), moving swirl = compression + trailing recovery stretch; both carry content in eV, the
difference is where the time cost sits, not whether content exists. Candidate check: does the moving swirl's dilation footprint
(sum of |M-1| or the second-order residue) come out ~2x the held one per unit energy?
Philip: "there is no mass :)" -> mass is a reification, for protons too; only content (energy, in eV) and its cell footprint.
Re-read the above: no "rest mass vs no mass" distinction; held vs moving is a difference in where the content's time cost sits
(held: under it; moving: compression + trailing recovery). The proton/photon comparison is content to content, per eV.
Flux runs, m 48, 30 spacings, a +2, v 1.5, no push (runs/flux*.log):
kappa | swirl | cells at swirl | trail | time cost swirl / trail / rest (total) | spacing | energy
.1 | +1 | -0.060 | +5.2e-3 | -9.0 / +9.9 / -0.9 (2.6e-11) | 13 | +1.8 %
.2 | +1 | -0.102 | +1.0e-2 | -14.1 / +19.3 / -5.2 (2.6e-11) | 11 | +3.3 %
.2 | none | -0.108 | +5.6e-3 | -14.6 / +10.3 / +4.3 (+0.062!) | 4.8 (lattice-scale flicker) | +14 %
-> content alone compresses its cells and the neighbours' recovery trails behind; total time cost evens out exactly; spacing
shortens with more content (13 -> 11), same direction as the push runs. Swirl doubles the trail (+5.6e-3 -> +1.0e-2 at .2) and
gives the clean long recovery; without swirl only lattice-scale flicker. The no-swirl run is NOT reliable: total time cost
nonzero and energy +14 % = the inertia floor max(1 + a e, 0.2) engaged (cells below e = -0.4), which breaks the Hamiltonian
form; rerun with a lower a or a smooth floor before using it.
Philip: gravity = two cell gradients meeting, but magnetism has a similar falloff; it could be cell-gradient related within a
system; what sets the boundary? -> reading from the net: a structure's compression is paid by nearby enlargement (fixed total);
where the payback is local the far footprint cancels to leading order and only a faster-falling remainder is seen (dipole-like:
magnet field 1/r^3, magnet-magnet force 1/r^4); the part NOT paid back locally is the slow 1/r^2-force footprint (gravity-like,
also Coulomb, Biot-Savart current element). Candidate boundary = the radius where the cumulative volume change around the
structure returns to zero (payback closes); inside it within-system gradients (magnetic-like), outside only the uncompensated
residue (gravity-like). Context sets it (finite reach, nested layers). Test: radial cumulative volume change and time cost around
held and moving content (flux runs) -> closing radius vs content and speed; falloff exponent inside vs outside.

## Boundary test (runs/state/: k{0.1,0.2}_{held,move}.npz + .log, radial.log, displacement.log; m 48, a +1, swirl +1, no push;
radial.py = shell means + cumulative of volume change and time cost around the content)
- Volume change is CONFINED: -0.2..-0.4 in r<1, falls ~r^-4 over r 2-5, ~0 beyond r ~6-7 (below the 1e-3 ringing).
- Cumulative volume change reaches -67 (k .1 held) / -91 (k .2 held) / -107 / -129 (moving) by r ~6-9 and STAYS there out to
  r 23 (box half-width 24): the payback is NOT in the neighbours; it sits in the farthest region (box corners, ~5e-5 per cell,
  below noise). Nearest cells are not enlarged in volume: they are stretched sideways and squeezed radially (shear, no volume).
- Radial displacement points inward everywhere and falls ~1/r^2: held exponent -1.8 (r 2-5), -2.07 (5-10), -2.3..-2.8 (10-16,
  box images); moving -1.4..-1.9 (the trail stretches it). = elastic "centre of contraction": displacement 1/r^2 with zero volume
  change outside the source (classical elastic result), i.e. a 1/r^2 footprint with nothing locally paying it back.
- Time cost follows volume (same shells), so the even-out is global, not local, for held content; moving content adds the
  grown trail (the local, link-made part).
- Held runs: shells r > 10 ring at 1e-3 (switch-on waves, no damping) -> radial sums past r 10 are noise there.
-> Answer to "what sets the boundary": in an elastic net the compression's payback goes to the CONTEXT's edge (box / farthest
region), not a local radius; the near field is pure 1/r^2 inward displacement (gravity-like, no cancellation). A local closing
radius (magnet-like, faster falloff) needs a reason for payback nearby: a partner of opposite sign (pair), a stiff shell, or the
moving trail. Caveat: periodic box = the context here; a sponge / open box would move the payback.
Philip: a photon is always moving; consider relativistic contraction; is the bow (like Earth rolling) slightly more compressed than
the tail? -> measured (runs/state/foreaft.log; tet volume change in cones |cos| > .7 ahead / behind, |cos| < .3 side):
held: ahead = behind exactly (symmetric), side differs (swirl axis = path axis).
moving v 1.5, k .2: r .5-1.5 ahead -0.018, side -0.46, behind -0.34; r 1.5-2.5 ahead +0.045, side -0.10, behind +0.19;
inward displacement r 2-4 ahead 0.0066, side 0.025, behind 0.30 (k .1 same pattern).
-> the TAIL is compressed, the bow is not (slightly enlarged); the compression lags the content. v 1.5 is at/above the net's
shear speed (12-18: across 0.9-1.4, along 1.6-2.0), so the net ahead cannot respond in advance: nothing precedes the content.
For a photon at c (= the net's own speed) the bow can never be compressed ahead of it. Strong side compression at k .2 (-0.46)
= flattening across the motion (cf. a fast charge's field pancaking across its path). Relativity's contraction is fore/aft
symmetric; a bow-heavy asymmetry would be a medium (wind) signature. Next: v sweep .3 / .6 / 1.0 to see the bow appear when
the content is slower than the net's waves, and the fore/aft ratio vs v/c_net.
Philip (correction): as the planet moves it causes cell contractions which release at the tail. -> the measured sequence is the
same (contract where content arrives, release + overshoot behind: v 1.5 k .2 behind r~1 -0.34 still contracted, r~2 +0.19
releasing), but at v 1.5 the whole sequence is shifted back of the content's centre because the content outruns the net's
waves. For a planet (far slower than the net's waves) the contraction should lead -> bow contracted, tail releasing. The speed
sweep tests the shift: contraction centre ahead/behind vs v/c_net.
Philip: normally we think the object contracts, but there is no object. -> contraction belongs to the cells the content passes
through; the "object" is the pattern of contracted cells, so "length contraction" = the pattern's extent along vs across the
motion changing with speed. Measurable in the net: extent of the contracted region (e.g. second moments of -es within r 4, along
x vs across) vs v / c_net, compared with sqrt(1 - v^2/c^2). Hint already: k .2 at v 1.5 side -0.46 vs ahead -0.02 (flattened
across the path). Add to the speed sweep.
Philip: the "object" can also be thought of as a cell-gradient modifier; same either way. -> in the net this is literal: the
content term kappa n^2 V/V0 is a local modifier of the cells' preferred size (equivalent to shifting their rest volume where n
sits); "object" = where the modifier currently acts, its footprint = the gradient it leaves. Pattern and modifier are two
readings of one thing; measure the footprint, not an object.

## Speed sweep (runs/state/k0.2_v*.npz, footprint.py -> runs/state/footprint.log; k .2, a +1, swirl +1, no push, same duration 20)
speed | contraction centre (+ ahead) | spread along / across (ratio; / held 1.035) | contracted ahead / side / behind r .5-2.5
0   | 0      | 1.29 / 1.25 (1.035; 1)     | -0.102 / -0.088 / -0.102
0.3 | -0.005 | 1.29 / 1.27 (1.011; .977)  | -0.104 / -0.091 / -0.102  (bow marginally MORE contracted)
0.6 | -0.065 | 1.25 / 1.42 (0.880; .850)  | -0.119 / -0.109 / -0.122
1.0 | -0.385 | 1.08 / 1.42 (0.761; .735)  | -0.054 / -0.160 / -0.069
1.5 | -0.913 | 0.68 / 1.48 (0.460; .444)  | +0.029 / -0.163 / +0.053
-> the footprint flattens along the motion smoothly with speed; widens across (1.25 -> 1.48). Implied c from ratio =
sqrt(1 - v^2/c^2): 1.40 / 1.14 / 1.47 / 1.67 -- inside the net's wave-speed range (0.9-2.0) but not one constant: Lorentz-like
in kind, not in form (lag adds to it: the centre falls behind ~v^2: .005, .065, .39, .91). Bow vs tail: at v .3 the bow is
marginally more contracted (-0.1037 vs -0.1016) = Philip's picture at low speed; from v .6 the lag wins. Short paths at low v
(6 spacings at v .3) may not be steady; energy within 0.2-0.9 %.
Philip: another factor is the speed differential in vacuum vs different media; a refraction is a kind of rebound. -> the 12-18
soft column (stiffness x .25 -> speeds x .5) was exactly such a medium and was the only setup where the trail repeated
cleanly (spacing 13/10/9.3): the edge between speeds made the rebound. Limitation: the mover's path is imposed, so it cannot
refract; refraction needs free content. Test: a free packet in the BCC net hitting a slab of different stiffness at an angle:
bend (Snell, expected for linear waves), reflected share, and the cells at the interface (contract / release, delay) = the
rebound itself; then a self-carried swirl (content riding its own compression) if one can be made.
Philip: doesn't Ohm's law suggest a kind of pinching / local compression preventing throughput? -> R = rho L / A is geometric:
throughput scales with cross-section, a narrowing (constriction) adds resistance (Maxwell spreading resistance rho/(2a) for a
neck of radius a); and current self-pinches (Bennett / z-pinch). Chain in net terms: flux buildup -> cell compression (today's
kappa runs) -> impedance change -> part of the throughput reflected or converted to local cell motion (heat). Caveats: Ohm is
linear (R independent of I) at ordinary currents, so a self-pinch can only be a small or saturated part; reflection is not
dissipation -- dissipation needs irregular cells (12-18 Lloyd glass dephasing ~ (kh)^3). Test: packet through a region
pre-compressed by held content (kappa .1 / .2): transmitted / reflected / left-behind share vs compression depth.
Philip: and this could matter across wavelength scales, radio vs X-ray. -> the ratio that matters is wavelength / size of the
compressed region (and / cell size): lambda >> region -> the wave barely sees it (weak scattering, Rayleigh ~ (size/lambda)^4,
radio passes around obstacles); lambda ~ region -> strong scattering / reflection; lambda << region -> ray-like, refracts and
reflects at its edges (the slab case). Real hooks: radio reflects off conductors and passes insulators; X-rays pass most
matter with index ~1 - 1e-6 (structure too slow to respond at that rate). Add to the compressed-region test: lambda 2 / 4 / 8 /
16 against region radius ~2 -> transmitted / reflected / left-behind vs lambda / size.

## Slab refraction (slab3d.py, runs/slab/; m 40, slab x 18-36, compression packet lambda 6, amp .02, 30 deg; energy to 2e-5)
kc | slab-centroid track angle | control-corrected bend | transmitted peak | incident side after entry | interface cells min/max
.25 (speed x.5) | 23.0 | -13.6 (Snell -15.5) | 0.75 | ~0.42 (t 14-22) | -0.057 / +0.084
1 (none)        | 36.6 | 0 (method bias +6.6) | 0.99 | ~0.01 | -0.016 / +0.019
2 (speed x1.41) | 30.4 | -6.2 (Snell +15)      | 0.90 | ~0.08 | -0.016 / +0.022
-> slower medium: bent toward the normal close to Snell (after removing the method's +6.6 deg bias); ~25 % turned back (more
than the 11 % normal-incidence estimate: oblique + compression/shear conversion); the interface cells compress and stretch
~3.5x more than in the control (the slow side piles the content up = the rebound), and NOTHING is left behind after passage
(interface mean ~1e-5): in a linear net the rebound is fully elastic. Faster medium: inconclusive, box too short (m 40: energy
leaving x 36 wraps to x 0 and pollutes the incident side and the track). Fix: longer box in x / open ends, angle from the
wave-front phase rather than the energy centroid.
Philip: Mach diamonds have a sort of shell that looks like a periodic wave. -> the jet boundary (shear layer between jet and
ambient) bulges and necks with the cells: at the free boundary an expansion reflects back as compression (sign flip) and vice
versa, so the shell IS the rebound surface and sets the period (Prandtl: spacing ~1.3 D sqrt(M^2 - 1)). Same structure as the
12-18 soft column (the edge made the trail repeat; rc 3 matched the jet rule 9.8 vs 10, rc 5 did not) and today's slab (the
slow side piles up at the interface, elastic). Test: rerun the column case with state saved and measure the column edge radius
along x behind the mover: does the edge bulge / neck with the same spacing as the squeeze pattern, in phase or shifted?
For the photon: the shell would be the edge between the content's compressed core and the surrounding cells (self-made).

## (a') long path at strength 2 (runs/long_m72_a2_s2.log; m 72, 60 spacings, a +2, v 1.5, swirl +1, inward push s 2)
squeeze behind: 2.5 -0.49, 6.5 +0.063, 10.5 -0.002, 14.5 +0.004, 18.5 -0.006, 22.5 -0.004, 26.5 -0.002, 30.5 +0.016, 34.5 +0.019,
38.5 +0.001, then 1e-3..5e-3 alternating. Pattern ----++++-+--+-++---------++++-+++++++++-+-++--+-++--+-+-+.
-> one strong compression/recovery, then a second bump at 30-35 behind (~1/25 of the first): possible refocus, BUT the run is
compromised: total time cost +5.6 (not 0) and energy +3.9 % = the inertia floor engaged (swirl cells -0.33 mean, some below
-0.4 at a 2); and over T 40 the start-up waves (speed 1.4-2) wrap the 72 box, so the 30-35 bump may be a wrapped front.
New: a one-sided (helix) part appears at s 2 (1e-3..7e-3; it was 1e-14 at s 1): the axisymmetry breaks at this strength.
Rerun needed with a 1 (no floor) and a sponge or longer box before reading the bump.
Philip: can we quantify the GR gradient difference between air and water and maybe derive the refraction angle? ->
GR (gravity-scale) part: self-potential Phi/c^2 ~ G rho R^2 / c^2 = 7e-25 for 1 m of water (7e-19 for a 1 km lake), 9e-28 for
1 m of air; Earth surface 7e-10. Water's n - 1 = 0.333: the gravity-scale gradient is ~24 orders too small. Refraction is the
EM-scale share of the same depression (ratio EM/gravity per proton ~1e36).
EM-scale count works: Lorentz-Lorenz (n^2 - 1)/(n^2 + 2) = (4pi/3) N alpha, with N = molecules per volume and alpha =
polarizability volume = each molecule's footprint (water 1.47e-30 m^3 = 9.9 a0^3; air 1.71e-30 = 11.6 a0^3):
water N 3.34e28, filled fraction .206 -> n 1.3332 (measured 1.333); air N 2.50e25, fraction 2.1e-4 -> n 1.0003 (1.00029).
-> the index is the share of space occupied by modified-cell footprints (count x footprint volume); per-molecule footprints are
nearly the same (~10 a0^3) for water and air, the difference is the count (1340x). Snell from it: 30 / 45 / 60 deg in air ->
22.0 / 32.1 / 40.5 deg in water. Model hook: in the net, n should follow from (count of content blobs x their footprint volume)
via the same formula; test = lattice of held content (kappa blobs) at several densities, packet speed through it vs
Lorentz-Lorenz. Caveat: alpha is taken from measurement here, not derived; deriving the ~10 a0^3 footprint is the real work.
Philip: could GR apply per mole (6e23)? -> N_A = 1 g / 1 Da exactly (6.0223e23): a conversion between the gram and the nucleon
mass, so any match through it inherits the gram (a human unit). Checks anyway: EM/gravity p-p 1.24e36 = N_A^1.518, p-e 2.27e39 =
N_A^1.655 (no clean power; N_A^1.5 = 4.7e35 is 2.6x off). 1 mol of water as a 1.6 cm drop: Phi/c^2 8.2e-28; x N_A = 4.9e-4,
near air's n - 1 (2.9e-4) but this depends on the drop size and on the gram -> coincidence, not a derivation. A unit-free count
would be per nucleon or per molecule; the real ratio to explain is the ~1e36 EM/gravity gap itself (memory: forces = one
depression; gap = how much of the depression is shared vs local).

## Column edge (runs/state/col3_s1.npz, col3_edge.log; edge.py; soft column rc 3 kc .25, s 1, swirl +1, v 1.5, a 0)
radial displacement behind the mover (bins to 22, box half-width):
behind | 3.5 | 5.5 | 7.5 | 9.5 | 11.5 | 13.5 | 15.5 | 17.5 | 19.5 | 21.5
core (r .9-2.6) | -.73 | -.73 | -.53 | -.24 | +.04 | +.11 | +.01 | -.03 | -.12 | -.17
edge (r 3)      | -.29 | -.43 | -.45 | -.36 | -.16 | +.06 | +.13 | +.03 | -.12 | -.11
outside (r 4-5) | -.12 | -.25 | -.30 | -.27 | -.18 | -.05 | +.07 | +.06 | -.03 | -.10
-> yes: the shell necks and bulges with the core: neck at ~7 behind, bulge ~15, neck again ~20 (one cycle ~13 at the edge,
squeeze spacing 10 from the ring). The edge follows the core with a lag of ~2 spacings (edge-core correlation .99 at lag 2):
over ~1.2 of radius in time 1.3 = ~0.9, the across-travel speed inside the soft column, so the shell is driven by the core
through the cells, not independently. Outside the column it continues, weaker, one more spacing behind. A Mach-diamond-like
shell: the edge carries the same periodic wave, delayed. (mean-subtracted sign patterns in the log are dominated by the first
deep neck; read the raw values.)
Philip: the GR results use G, so they're suspect anyway. -> yes: every gravity number today (G m_p/(r c^2), Phi/c^2 for
water/air, EM/gravity 1.24e36 / 2.27e39 / 4.17e42, alpha_G) is G x masses. G is calibrated on bulk bodies (torsion balances at
cm-m, planets); inverse-square gravity is only tested down to ~50 micrometres; nobody has measured proton-proton gravity. So
"per-proton" values extrapolate a bulk calibration (G = fudge factor in DST, memory project_dst_proton_model). The Lorentz-Lorenz
refraction (count x footprint) does not use G and stands.
Philip: yet G does help with observations, so it likely accounts for something. -> what observation fixes is the product G M
(Sun's G M known to ~1e-10, G alone to ~2e-5): the footprint strength of a body; M is then inferred through G. So G = the
conversion between content count (nucleons, ~ inertial mass) and far footprint = the share of each unit of content's depression
that reaches far away. Constraints it must carry: (1) the same share for all materials (equivalence principle, composition
independent to ~1e-15: the share does not depend on chemistry / EM structure); (2) binding energy shares too (lunar laser
ranging: gravitational self-energy falls like the rest to ~1e-4); (3) one constant from lab to planets (cm to AU). In the net:
the uncompensated (1/r^2) part per unit content, which today's held-content runs show IS the whole compression for an elastic
net (payback at the context's edge). G would then measure the context's response, not a property of the content.
Philip: the idea that we know the mass of the Sun is kinda nonsense. -> agreed: what is observed is orbital size and period
(G M from a^3 / T^2, lengths and tick counts only). "M_sun = 1.989e30 kg" = G M divided by a lab G, which assumes the same G
from a torsion balance to the Sun and that mass is what sources the footprint. The solid quantity is the footprint strength
(G M, units length^3 / time^2); M itself is a model output.
Philip: we should acknowledge uncertainty bounds on our signposting. -> tiers for today's signposts:
(1) observed: refractive indices (water 1.333, air 1.00029), number densities, polarizability volumes (measured), G M of bodies
    (from orbit size and period), Lorentz-Lorenz match (n 1.3332 / 1.0003) -- holds without G.
(2) inferred through G or a model: per-proton dilation 1.5e-39, Phi/c^2 for water/air/Earth, EM/gravity 1.24e36 / 2.27e39 /
    4.17e42, alpha_G, every body's "mass" -- assumes bulk G applies unchanged to single particles / the Sun.
(3) unit artefacts: anything through N_A (the gram) -- the mole x Phi coincidence.
Saved as memory feedback_signpost_uncertainty.
Philip: N_A is defined via the gram but has a physical basis in carbon-12? -> yes, half of it: the dalton = 1/12 of a C-12 atom
(physical; 931.494 MeV, below the free nucleon masses 938.27 / 939.57 by C-12's binding ~7.7 MeV per nucleon). Pre-2019 N_A =
atoms in exactly 12 g of C-12 (measured); since 2019 N_A is fixed exactly (6.02214076e23) and defines the mole. So N_A = 1 g /
1 Da = a physical unit (C-12 share) against a human one (gram): counting atoms is physical, the value 6.02e23 is set by the gram.
Tier 3 stands for the number; the dalton itself is tier 1.
Philip: Maxwell continuous vs discrete derivatives: the error varies, and there are breakdown points where Maxwell is known
wrong (photon-photon scattering). -> two different deviations: (i) discrete-derivative error is LINEAR (dispersion ~ (kh)^2,
anisotropy, 12-18 tables): packets still superpose, no scattering; (ii) the observed breakdown is NONLINEAR: light-by-light
scattering (ATLAS 2017, Pb-Pb ultra-peripheral; tier 1), Euler-Heisenberg low-energy cross-section ~ alpha^4 (Compton length)^2
(E / m_e c^2)^6: 2 eV 4.7e-68 m^2, 10 keV 7.3e-46, 500 keV 1.1e-35 (formula invalid near the pair threshold); field scale Schwinger 1.32e18 V/m.
For the cell model to reproduce it, scattering must come from the cells changing with content (floor, size->time link), not
from the derivative error. Strong constraint (Furry: odd photon numbers cancel; no 3-wave mixing in vacuum): the lowest
nonlinearity must be EVEN in the disturbance (quartic energy, 4-wave mixing): our stiffening b e^4 term is of that kind; the
size->time link (M = 1 + a e) is ODD and would make vacuum 3-wave mixing (a photon splitting into two) unless it cancels by
symmetry. Test: two packets crossing in the BCC net: (a) linear, (b) b-stiffening, (c) link a; scattered energy vs amplitude
(4-wave: ~A^6 total for equal beams vs 3-wave ~A^4) and vs wavelength (EH ~ omega^6 at fixed amplitude) -> which rule passes Furry.
Philip asked what Euler-Heisenberg is / is it non-conservative. -> conservative: a Lagrangian (Maxwell + (2 alpha^2 / 45 m_e^4)
[(E^2 - B^2)^2 + 7 (E.B)^2], natural units), so energy and momentum are conserved; 2 photons in, 2 out, redistributed in
direction/frequency (4-wave mixing). Standard story: the vacuum's response saturates at strong fields (field-dependent
permittivity), attributed to virtual electron-positron pairs. Observed: Delbrueck scattering (photon off a nucleus' field), light-
by-light (ATLAS 2017), photon splitting in strong fields; vacuum birefringence (hint, neutron-star polarization 2016; lab PVLAS
not yet). DST reading candidates: vacuum = finite-capacity puddle (memory 12-11) -> response stiffens with load; the m_e^4 scale
= the electron (lightest charged content) sets where the vacuum's capacity runs out; "virtual pairs" as bookkeeping (12-17).
Philip: a stencil is a numerical thing; the reach distance in reality is finite but contextual. -> then the two "orders" meet:
if the coupling reach (how far a cell's state acts per tick) depends on context, (i) the linear dispersion error is itself
contextual (a medium's n(omega) could be reach variation, not polarizable stuff), and (ii) if the reach depends on the local
load, the amplitude enters the coupling = a nonlinearity; Furry-compatible if it depends on load magnitude only (compression
and expansion alike: reach ~ 1 + c |e|^2 -> quartic energy). A single travelling wave would still have to feel nothing (EH
invariants vanish for one plane wave) -- a sharp test for any reach rule. Candidate net test: edge coupling extended to next
neighbours with a weight set by local strain magnitude; check one packet alone (no self-change wanted) vs two crossing.

## (a'') strength-2 long path rerun, clean (runs/long2_d45.log, long2_d60.log; m 72, a 0.5, s 2, ramp 2, sponge 8; v 1.5, swirl +1)
Energy within 0.6-0.75 % incl. sponge; total time cost 2e-11 (no floor). Cells at the swirl -0.72 / -0.74 (deep: nonlinear regime).
Trail now SHRINKS (-3.7e-3 / -1.2e-2): with a .5 the link is too weak to hold the grown stretch (a 2 runs: +1.8e-2..+3.6e-2).
Bump test (same feature at the same distance behind in both = travels with the mover):
behind  | d45 squeeze | d60 squeeze
~22-23  | -0.060      | -0.133
~26-27  | +0.029      | +0.015
~30-35  | -0.013/+0.018 | +0.075 / -0.088
lead (2.5-6.5) -1.07..-0.83 / -1.10..-1.14
-> a feature at ~22 behind appears in both (mover-attached, ~5-12 % of the lead): a second compression cycle after the first
recovery = weak refocus, not a start-up front (sponge + ramp in place). d60 shows a third swing at 30-35 behind. Spacing of
the late cycle ~10-12. Helix (one-sided) part grows to 0.02-0.04 (10-30 % of the squeeze at 18-34 behind): the axisymmetry
breaks at this strength; with a single seed it is a pattern instability or lattice-direction effect (BCC), not yet a helix.
Caveat: -0.72 mean compression at the swirl is close to tet inversion; check minimum tet volume before leaning on it.
Philip: configure a cylinder with periodic ends and ignorable walls for an idealised bounded wavelength. -> built cyl3d.py:
BCC net cut to a cylinder (radius R) with the axis periodic (ends joined, length = whole number of wavelengths), walls free /
fixed / sponge; free compression wave (optionally with a twist part) launched one-way, no drive, runs indefinitely. "Walls
ignorable" is tested, not assumed: same result under all three wall types = ignorable. Smoke (R 6, core width 2): the core
loses half its amplitude in a few transits and ~20 % of the energy reaches the wall -> a narrow linear core diffracts; walls
matter there. Running R 16, core 3, 4 wavelengths of 12 in length 48, T 200 (~ 6 transits), 3 walls x twist 0/1 (runs/cyl/).
Philip: impose background cell gradients (e.g. a core along the cylinder); isn't there something in Maxwell about no magnetism
at the very centre? -> yes: a wire with uniform current has B ~ r inside (zero on the axis: enclosed current zero), ~ 1/r
outside; a current on a tube's surface gives B = 0 everywhere inside (AB: A still nonzero). Same shape as a Rankine vortex
(speed ~ r in the core, 1/r outside) -- fits "magnetism = substrate circulation" (12-01). Optics too: a twisted (orbital angular
momentum, Laguerre-Gauss) beam has a dark axis (phase singularity, donut). Our twist part ~ r g(r) is zero on the axis as well.
Background gradient plan: soft (slower) core r < rc with a smooth stiffness profile = a graded-index fibre: it should guide the
wave (bend it back toward the axis) and make the walls ignorable by itself; compare uniform vs soft core vs stiff core.
Cylinder, uniform net (runs/cyl/R16_tw{0,1}_{free,fixed,sponge}.log; R 16, core 3, 4 x lambda 12, T 200, energy to <1e-3):
walls are NOT ignorable for a plain linear core: sponge absorbs 30 % by t 20, 76 % by 40, 98 % by 200; core amplitude falls to
0.08. Free / fixed walls hold the energy but only by sending it back (core share 0.07-0.44 sloshing, near-wall share up to 15 %
free). Diffraction length ~ k w^2 / 2 ~ 2.4 cells: the core spreads within one wavelength. Twist part changes nothing at this
amplitude (linear). The axial-overlap measure is uninformative (a sinusoid always matches itself); use absorbed share and core
share. -> something must confine; running graded cores with the sponge wall (soft .25 / .1, rc 4 / 6; stiff x4).
Philip: does a single photon spread out? that would mean the wavelength is not constant. -> in the standard account spreading
is transverse (diffraction: divergence ~ lambda / (pi w0)), the wavelength along the travel stays fixed (frequency conserved in
vacuum; only a tiny Gouy phase as the axial k shortens with spread). Observed (tier 1): spectral lines from distant sources
arrive unchanged apart from redshift; single photons are detected at one point, the spread pattern only builds up over many
(double slit); stellar light at Earth has a transverse coherence of metres (van Cittert-Zernike; stellar interferometers),
consistent with spread from the source's angular size. Reading for DST: if the photon is a structure (12-18), the spreading
envelope may belong to the many (the product), not to each one; a single structure that does not spread needs something
holding it (nonlinear self-confinement, a self-made shell, or the background) -- which a linear net cannot give (today:
core gone within ~1 wavelength). This is the case for the graded / self-made core runs.
Philip: so a single photon shouldn't spread; a cylinder that is essentially one period should be infinite and contained. ->
criterion for the cylinder: sponge-walled absorbed share -> 0 and core share constant over many transits (walls ignorable
because nothing reaches them). A uniform linear net cannot do it (any finite core diffracts). Containment has to come from:
(a) a background gradient (graded core, running) -- but in vacuum there is no imposed core;
(b) self-made: the wave's own load makes its core slower (self-focusing). Sign check: Euler-Heisenberg raises the vacuum's
index with field (slower where loaded) = self-focusing sign; an EVEN (Furry-compatible) softening, stiffness / (1 + s e^2),
does exactly that, and saturates (no 3D collapse, which pure Kerr has). Our size->time link is the wrong sign for this
(compressed cells tick faster -> defocusing) and odd. -> next build: --soft s (even softening) in the cylinder; look for the
amplitude at which the core stops spreading (absorbed share flat), and its width vs amplitude (soliton family).
Graded core (runs/cyl/R16_core*.log; sponge wall, R 16, launch core width 3, lambda 12):
core | absorbed t 20 / 60 / 100 / 140 / 180 | core share t 180 | core amplitude t 180
uniform (earlier)  | .30 / .82 / .91 / .96 / .98 | .29 | .09
soft x.25, rc 6    | .01 / .17 / .41 / .49 / .56 | .73 | .42
soft x.25, rc 4    | .01 / .31 / .50 / .63 / .69 | .67 | .31
soft x.1,  rc 4    | .01 / .09 / .18 / .22 / .26 | .94 | 1.66 (concentrates)
stiff x4,  rc 4    | .92 / .99 / 1.0 / ... | -- | .001 (expels)
-> a slower core guides (graded-index fibre), a faster one expels; the slower the core the better it holds; with x.1 the leak
rate halves each ~80 (the launched shape sheds what is not the guided mode, the rest stays: core share .94 and rising
amplitude). Energy within 3e-5 (stiff case 1.5e-3, dt marginal for x4 speeds). So containment is possible with a slow core;
the question is whether the photon can make its own (softening runs).
Philip: the core could well be an entanglement product that the light follows. -> fits memory "entanglement = tension canal"
(waves emergent from geometry) and "emitter = receiver": the slow core would be made by the emitter-receiver pair, a canal
between them, not by the photon alone and not imposed. Today's graded runs say what the canal must be: slower (softer) cells
along the line, ~x.1-.25 of the surround's stiffness over a few cells' radius to hold a lambda-12 wave. Elastic hint from the
held-content runs: two compressions pull the cells between them toward each -- along the line the cells are stretched
axially and squeezed across (shear; volume change ~0 outside the sources), so any canal comes from that ANISOTROPIC strain
(axial edge stretch), not from volume. Test: two held contents (kappa) d apart in the net; map axial edge strain and volume
along the line; then the wave speed along vs off the line -> is there a slow, guiding canal, and how does it scale with d?
Self-softening (runs/cyl/R16_soft*.log; sponge wall; stiffness / (1 + s e^2)):
s, amp (s e^2 at peak) | absorbed t 20 / 60 / 100 / 180 | core amp t 180
100, .05 (.25) | .27 / .81 / .91 / .97 | .09
100, .1 (1)    | .20 / .78 / .89 / .97 | .15
400, .05 (1)   | .20 / .78 / .89 / .97 | .14   (same as the line above: depends on s e^2 only, as expected)
uniform linear | .30 / .82 / .91 / .98 | .09
-> at s e^2 <= 1 the self-made slowing is too weak: the core spreads before the load can hold it, the load then drops, and
it is gone (absorbed .97). The fixed soft core needed x.1-.25 stiffness to hold; an oscillating load averages the softening
(about half over a cycle), so the self-made version needs s e^2 ~ 10+. Next: s e^2 10 / 30 (s 4000 / 12000 at amp .05).
Strong self-softening (amp .05): s 4000 (s e^2 10) absorbed .03 / .39 / .68 / .82 / .90 (t 20/60/100/140/180), core share .34;
s 12000 (30): absorbed .01 / .22 / .43 / .58 / .70, core share .74-.88 throughout, core amplitude rises x3-7 (focuses), but the
axial overlap with the launched wave falls to .06-.17: the self-held core keeps energy but loses the wave's form (breaks into
spikes / other wavelengths; softened cells near zero stiffness = local speed -> 0). Energy drift 8e-4.
-> self-made slowing does confine (leak rate ~1/3 of uniform at s e^2 30) but not as a clean repeating wave; no soliton yet.
The fixed soft core (x.1) held the form AND the energy. Open: a saturating rule that softens to a floor (not to zero), e.g.
stiffness (kmin + (1 - kmin) / (1 + s e^2)), and a launch shape matched to the guided pattern instead of a gaussian.

## Evening 12-19 (back 18:55)
Built: cyl3d --kmin (softening to a floor: stiffness kmin + (1 - kmin)/(1 + s e^2)) and --init (start from a saved state: the
guided state of the imposed x.1 core, then remove the imposed core and let self-softening try to hold it = removing one imposed
piece). mover3d prints cell-volume extremes. canal.py: two held content blobs (kappa) d apart, damped relaxation, static map
along the line (volume, axial / across edge strain) on the line vs offset, then small pulses timed along the line vs offset.
Canal trial (m 24, d 8): between the blobs the line is stretched axially (+2.0e-2 at the midpoint), squeezed across (-7.9e-3),
volume +2.3e-3; offset r 4-5 ~1e-3. Pulse along the line ARRIVES EARLIER (speed x1.037), offsets unchanged: in a plain
(no-link) net the tensioned canal is FASTER = anti-guiding. A slow canal needs the size->time link (volume +) or a softening
with stretch. Running m 48, d 16 (pair + single-blob control).
MIN CELL VOLUME, s 2 (runs/s2_mintet.log; m 48, a .5, s 2, ramp, sponge): volume change min -3.25, max +5.20; 1096 cells
below -0.8, 650 INVERTED (inside-out) of 1.33e6. -> every s 2 mover result is on a broken net: the 12-19 "weak mover-attached
second cycle at ~22 behind" (long2_d45/d60) and the s 2 spacing (6.3) / helix part are NOT usable. s <= 1 (swirl cells -0.2
mean) not checked for inversion yet; flux runs (kappa .1/.2: -0.06..-0.15 mean, push 0) less exposed.
Guided state saved (runs/cyl/guided_k0.1.npz, x.1 core, t 200). Running: imposed core removed at that state, self-softening
s 0 (control) / 1200 floor .1 / 3600 floor .1 / 3600 floor .25.
From guided state, imposed core removed (runs/cyl/fromguided_*.log; start strain rms .0055, max .024):
absorbed by t 180: no softening .983 | s 1200 floor .1 .979 | s 3600 floor .1 .967 | s 3600 floor .25 .974; core amp .08-.24.
-> once the imposed core goes, the guided wave leaves; self-softening at these s barely slows it (s e^2 rms ~.04-.11: too
weak; making it strong enough would just turn the cells into a fixed soft core wherever any wave sits).
Conceptual check against Euler-Heisenberg: the vacuum's own nonlinearity is built from E^2 - B^2 and E.B, which vanish for a
single plane wave -> one photon cannot self-focus through the vacuum's nonlinearity at all. So self-softening by a lone wave
is not the route (it contradicts the observed form). Containment of a single photon has to come from context: partner/canal
(emitter-receiver), the background, or a structure that is not a plain wave (the "photon = structure, wave = product" reading).
Canal, m 48, d 16 (runs/canal/pair_d16.log/.npz; single control failed to start -- shell cwd; not rerun):
midpoint on the line: axial edge strain +3.3e-3, across -1.3e-3, volume +5.6e-4 (d 8: +2.0e-2 / -7.9e-3 / +2.3e-3 -> falls
~d^-2.6). Offset r 4-5 ~1e-4..9e-4. Reading: each held content is an elastic centre of contraction -> around it cells are
stretched RADIALLY (du/dr = +2A/r^3) and squeezed tangentially (-A/r^3), in every direction; between two blobs the radial
stretches of both point along the line and add. Each blob's own stretch at 8 (~1.6e-3) x 2 = 3.3e-3 = the midpoint: a linear
superposition, no extra "canal" structure. Pulse along the line 0.7 % faster (one time step of resolution), offsets unchanged.
-> in this net two held contents make a weak, FAST line (anti-guiding), falling ~1/d^3 like any dipole-ish near field; no slow
canal. A tension canal that guides would need stretched cells to be SLOWER (size->time link sign: bigger = slower) or a
coupling that is not a superposition (something carried between the partners).
Canal with the size->time link (runs/canal/link_a{0,2,20}.log; relaxed pair d 16 reused, inertia frozen at the held state,
dt .025, interpolated arrival; pulse from 2 past one blob to 2 before the other, 12 cells):
a | inertia midpoint / at blobs | speed ratio on the line | offset 8 | peak signal on the line
0  | 1.0000 / 1.00 | 1.0077 | 1.0000 | 0.97x
2  | 1.0011 / .53  | 1.0036 | 0.9991 | 1.02x
20 | 1.0112 / .20 (floor; 576 cells) | 0.814 | 0.9999 | 1.66x
-> with a 20 the line turns strongly slow and the arrival is stronger (focusing-like), offsets unchanged. But the midpoint's
+1.1 % inertia accounts for ~0.6 % only; the 19 % comes from the blob-adjacent cells the pulse starts and ends in (mixed
volume changes -0.04..+0.013 -> inertia .2..1.26 at a 20). So this is not yet a canal reading. Clean version: launch and
detect away from the blobs (middle 8 cells only), and a transverse profile of arrival time across the line at the midpoint.
Canal, middle 8 cells only (runs/canal/mid_a{0,2,20}.log; launch/detect >= 4 from each blob; plain reference timed once on the
line): speed ratio vs plain at offsets 0 / 1.5 / 3 / 5 (offset 8 below):
a 0:  1.0004 / 1.0114 / 0.9999 / 0.9999
a 2:  1.0032 / 1.0125 / 0.9992 / 0.9996
a 20: 1.0007 / 1.0115 / 0.9998 / 0.9999
-> no slow canal in the middle at any link strength (<= 0.3 %); the +1.1 % at offset 1.5 is the same for a 0 and a 20 = lattice
position of that line (plain reference was timed on the axis only), not physics. The 19 % slowdown at a 20 was entirely the
blob-adjacent cells. Two held contents at d 16 in this elastic net leave the space between them essentially unchanged for
waves (strain ~3e-3 -> speed effects ~1e-3): no guiding canal from superposed elastic footprints, link or not.
offset 8: a 0 0.99997, a 2 0.99949, a 20 0.99992 -> flat; confirms no canal.

## Handover summary (moved from agent.md, 2026-12-21)
0. RESUME 12-19 (Philip: photon as a cycling pressure system): exp/2026/12/18/relax/mover3d.py. (a) longer path: --m 72
   --dist 60 --a 2 --v 1.5 --swirl 1 (does the self-made grown channel refocus into a repeating chain?; m 48 run ~35 min with the
   link at 7 parallel, m 72 ~3.4x); (b) matched impedance (volume stiffness / (1 + a e) with the inertia link); (c) off-centre /
   precessing drive for a helix; (d) spacing vs strength with the link (s .5/1/2). Logs: relax/link/, column/, mover/.
   12-19 DONE (exp/2026/12/19/status.md): (d) stronger swirl repeats with shorter spacing (s 1: 12, s 2: 6.3; s .5 none),
   trail growth ~ s^2; (b) matched impedance same (+1.9e-2, spacing 9.2); push test: recovery shape appears without compression
   (x6 weaker), push of either sign strengthens it; (a) s 1 long path: decays, no sustained chain. Philip 12-19: photons likely
   compress cells (minor), diamond = redirection/recovery; one compression -> neighbours enlarge; time dilation evens out (total
   time cost fixed to 1st order); local flux buildup -> compression across structures; full period needed to cohere.
   12-19 later (status.md has all): flux content (pinch coupling) compresses without push, time cost evens out exactly; held
   content = elastic centre of contraction (1/r^2 displacement, payback at context edge, no local boundary); speed sweep:
   footprint flattens along motion (Lorentz-like, implied c not constant), lag behind; slab: slow medium bends ~Snell,
   elastic rebound; column edge necks/bulges with the core (lag 2); s 2 clean rerun: weak mover-attached 2nd cycle at ~22
   behind; Lorentz-Lorenz count x footprint gives n (air/water) without G; signpost tiers (memory feedback_signpost_uncertainty);
   Euler-Heisenberg / Furry: vacuum nonlinearity must be EVEN, vanish for one plane wave. Periodic cylinder (cyl3d.py): linear
   core spreads (walls not ignorable); slow graded core guides (x.1 holds 94 %); self-softening confines partly but loses form.
   Evening 12-19: s 2 mover runs INVALID (650 inverted cells; drop the 2nd-cycle / s 2 spacing / helix readings); removing
   the imposed core from a guided state loses the wave even with self-softening (floor), and EH says a lone plane wave cannot
   self-focus anyway -> single-photon containment must come from context; two held contents (canal.py): superposed elastic
   footprints, no slow canal in the middle at any link strength (<= 0.3 %). NEXT (discuss): a canal from something CARRIED
   between partners (exchange), not static overlap; crossing packets for Furry; check inversion in s <= 1 runs.
