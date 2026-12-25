# 2026-12-07

- photon/ (photon.py): integer photon on the Kelvin pairing. Speed independent of amplitude (2^20 down to 8); mode
  survives to amp ~64 (>= 94 % over 50 periods), fades below as rounding feeds other modes; freezes at amp <= q/2.
  Directions: runs match Bloch to 0.3 %; anisotropy ~0.5 % at lambda 8, ~1e-3 at 16, same (cell/lambda)^2 as the
  dispersion.
- charge/ (antenna.py): cycling monomer pair (pair handoff as current) emits at its cycle frequency; energy ~T^-3.6
  (Larmor T^-4); angular pattern unclear (periodic box, near zone) -> needs sponge + bigger box. Preliminary.
- fig/ (charge/viz.py): dispersion, photon mode, antenna map; antenna shows an on-axis stripe contradicting sin^2 theta -> unresolved.
- charge/big_antenna.py (96^3, sponge): dipole pattern sin^2 theta confirmed (stripe was the periodic box); far-shell
  field ~Larmor at short T (T6->8 3.0 vs 3.16); sponge-absorbed power T^-2.25, unresolved (radius scan next).
- Sponge bug fixed (plaquette damping indexed wrongly). 96^3: power T^-4.03 (Larmor), falloff r^-1.9..-2.0 (inverse
  square emerges); angular pattern equator-peaked but axis ~0.3 of equator + shoulder at the hex cone: open.
- Squareness (azimuth.py): symmetric source 9 % at lambda 7, 3 % at 15 (coarse, ~(cell/lambda)^2); one-path source adds a few % that stays (source shape).
- beam/: circular photon native (turns once per period, |E| const 4e-3); finite beam diffracts as Gaussian-beam theory (1-2 % to z_R; <=5 % low later, likely box clipping); no self-confinement in the linear field.
- receiver/ring.py (IDEALISED point charge with mass): self-field restores it (omega ~ m^-1/2, no spring), rings and decays by radiation (Larmor-like).
- receiver/absorb.py: idealised charge absorbs resonantly at its own (emission) frequency, ~50x, width few %.
- receiver/medium.py (stand-in only; real medium needs atoms, deferred): idealised charge array gives a refractive index: n>1 below charges' resonance, <1 above, n-1 ~ density, two hybrid branches near resonance.
- twoscale/ (Philip: prolong/restrict before the sqrt(24) band): ratio-3 restriction = sum of 27 fine bond fluxes,
  Gauss exact; per-k prolongation (smoothest, charge-free, round trip exact). Photon drift coarse vs fine = pure phase
  lag, dw/w ~ (cell/lambda)^2 (1.4e-3 at lambda 16), prediction matched to ~1 %. Gapped band (disperses, not flat)
  has no smooth fine counterpart (prolongs to fine aliases at ~2.4x omega^2): likely coarse-cell artefact; time test next.
- twoscale/gapped.py: gapped packet stays localised on coarse only; fine image mismatches O(1) within 0.2 period and spreads (0.94 -> ~0.2 within 3 cells): coarse-cell artefact, not a particle candidate.
- compact/: compact (cycle) field: photon survives for flux << pi, strong photon thermalises (no structure). Seeded monopole pair: persistent localised defects (one-cell core), attract and annihilate into radiation at sep <= 4; sep 10 pinned 150. Open: core convergence, pinning, translation.
- compact two-scale: monopole core/motion do NOT converge (core -> one fine cell, refined pair pinned while coarse annihilates): cell-anchored artefact; only 2 pi flux + far field real. Nonlinearity at cell scale cannot give finite structure.
- trap/: regional self-focusing (acts on E only) up to 55 % slowdown: no trapping (wide or one-lambda packets, R lambda/2lambda). Gapless field -> no bound modes; need rotation (whispering gallery, exp lifetime in l) or a gapped context. Next: rotating high-l ring modes.
- trap/ring.py: unsaturated rule collapses (fixed: saturable, finite stretch). Saturable: rotation (l) and well depth both delay escape monotonically (t=10 retention 0.07 -> 0.90) but nothing persists; guessed IC above light line. Next: SCF self-consistent mode.
- trap/scf.py: SCF converges but the long-lived state fills the box (lifetime set by box size, profile spreads to the sponge): no localised rotating mode. Rule class rejected at these parameters; gapped context next (Philip's call on what supplies the gap).
- vortex/: PHARE relaxed spheromak ic_b.npz = compact purely poloidal dipole (toroidal 0.1 %); file has div B ~3x curl (patch artefacts), derivative diagnostics unusable; need raw PHARE time series for the spheromak -> dipole decay.
- vortex/shells.py: six coherent spherical shells in log|B| at r 1.33..4.62, +-40 %, spacing shrinking outward (0.90 -> 0.55); need time series: outgoing shed fronts vs standing vs numerical.

# Handover summary (moved from agent.md, 2026-12-16)

## A-6. 2026-12-07 (notes: `exp/2026/12/07/status.md`; READMEs in `photon/ charge/ beam/ receiver/ twoscale/
compact/ trap/ vortex/`; figures `exp/2026/12/07/fig/`)

Field = lattice-gauge leapfrog from bloch.py (E on bonds, B on the 24 plaquettes). `charge/big_antenna.py build(n)` =
vectorised incidence (96^3 = 21 M plaquettes in seconds). Plaquette arrays are TYPE-major (k = type * n^3 + site);
a site-major sponge once damped B inside the box (bug, fixed). `twoscale/ops.py lattice(n)` also returns G (gradient).

Linear light (all pass):
- photon/: integer photon speed amplitude-independent (2^20 -> 8), in mode >= 94 % / 50 periods down to amplitude ~64,
  freezes <= q/2; [100]/[110]/[111] match Bloch to 0.3 %.
- charge/ antenna (sinusoidal pair hop = current, 96^3, sponge): power T^-4.03 (Larmor), intensity r^-1.9..-2.0,
  equator-peaked; squareness coarse part ~(cell/lambda)^2 (9 % at lambda 7, 3 % at 15) + a few % from a one-path source.
- beam/: circular photon native; finite beam diffracts exactly as continuum (no self-confinement); split.py: rotating E
  with its B goes one way, with B = 0 splits 50/50 into opposite helicities (rotation fixes axis, E-B phase direction).
- receiver/ (IDEALISED stand-in point charge, labelled): self-field restoring (omega ~ m^-1/2), Larmor-like decay,
  resonant absorption ~50x; array gives an index (n>1 below resonance, <1 above, n-1 ~ density, hybrid branches).
  Philip: a real medium needs atoms -> media / Snell deferred.
- twoscale/: ratio-3 restriction (sum of 27 fine bond fluxes, Gauss exact), per-k prolongation `bops.prolong_k`
  (smoothest, charge-free, exact round trip; global LU = 23 min, unusable). Coarse vs fine photon differ only by phase
  lag dw/w ~ (cell/lambda)^2 (1.4e-3 at lambda 16), predicted to ~1 %: L0 correction shrinks on refinement.

Particle candidates (all rejected so far):
- Gapped "sqrt(24)" band: disperses (not flat), no smooth fine counterpart; gapped packet persists on coarse only,
  fine image dephases in 0.2 period and spreads -> coarse-cell artefact.
- compact/ (cycle field, per-plaquette wrap): photon fine for flux << pi; strong light thermalises; native monopoles
  (Polyakov) persist / annihilate on coarse but core -> one fine cell and motion pinned under refinement; and no
  monopoles exist in reality -> per-cell nonlinearity rejected (also breaks the E-only source asymmetry).
- trap/ (regional saturable self-focusing acting on E only, B = accumulated circulation): unsaturated collapses; no
  trapping of packets or rotating rings; SCF ringdown (scf.py) converges to box-filling clouds (lifetime set by box).
  Reason: gapless field -> oscillating patterns always leak.

Reframe (Philip 12-07, recorded in memory):
- Dipole = self-feeding vortex, perpetual in zero friction; steady circulation (omega 0) does not radiate -> no gap
  needed. Magnetism secondary, downstream of rotation (B = accumulated circulation of E; Larmor theorem, Einstein-de
  Haas); rotation is a plane (two inseparable directions, B lives on plaquettes); poloidal may be rotation drag (Van
  Allen ring current, Jupiter magnetodisk, dynamo Omega/alpha).
- PHARE relaxed spheromak `/home/p/git/phare/master/ic_b.npz` (hybrid, 100 ppc, approximate, to be redone; kinetic
  electrons may differ): compact purely poloidal dipole (toroidal 0.1 %), central column = the self-feeding vortex;
  log|B| shows 6 spherical shells r 1.33-4.62, spacing shrinking outward (vortex/shells.py). File has div B ~3x curl
  (derivative diagnostics unusable). Origin of "neutron = spheromak -> proton = dipole"; targets for a redo: shed
  toroidal energy ~0.14 % (n-p 1.293 MeV), mu_n/mu_p ~ -0.68, shells moving vs standing (save time series), a rotating
  variant.
- Pairs: light makes particles only in opposite pairs (gamma gamma -> e+e- 1.022 MeV ... p pbar 1.877 GeV, higher
  tier); two meeting entities force opposed rotations; antimatter = counter-rotating (antineutron moment +1.91 vs
  -1.91). Fits frictionless circulation (Helmholtz: vortex lines cannot end, created only as opposite pairs).
- Also discussed (memory): Stark / |psi|^2 as switching density, all-or-nothing events, emission as needle-like
  pinch (Einstein Nadelstrahlung), alpha = e^2/(2 eps0 h c) = Z0/(2 R_K) (no pi; Z0 a units artefact), pi rational on
  a mesh, QCD as signposts only (substrate axiomatic, QCD's givens look structured).

### Next for A (12-08)
1. Flow rule: the switching carries its own circulation. Requirements: discrete Kelvin (circulation conserved on
   loops), frictionless, saturating (finite stretch), acts on E / switching with B downstream (no monopoles),
   regional not per-cell nonlinearity, reduces to the linear photon at small amplitude. FIRST review the old DST
   circulation-transport rules (memory: coherent winding transport, spheromak decay Hopf IC, step() gauge sector)
   against these requirements before designing new.
2. Tests, in order: photon control; seed spheromak -> does it relax to a self-feeding dipole (shed fraction, shells);
   rotating vs not (poloidal from drag?); persistence + self-propulsion (vortex ring speed); head-on packet collision
   -> opposite-circulation pairs only, above a threshold; two-scale test of the core.
3. Local prolongation (for AMR): stencil version of bops.prolong_k, checked against it.
Deferred: atoms / media / bending; gapped-context route (only if the flow rule fails).
